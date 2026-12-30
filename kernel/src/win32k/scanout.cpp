// The display as the graphics kernel offers it to the window manager: one source with one picture, which a present
// with the flag Flip changes, and a vertical blank at the configured refresh rate (60 times a second by default).
//
// There is no picture to exchange: the frame buffer is the one that the app shows (host.hpp). A flip copies the parts
// that are new, so that the buffer it came from is free again when the present returns.
#include <sys/mman.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include "../boot.hpp"
#include "../log.hpp"
#include "../syscall.hpp"
#include "draw.hpp"
#include "dxgk.hpp"
#include "host.hpp"
#include "session.hpp"
#include "win32k.hpp"
#include "window.hpp"

namespace pn::win32k {

using namespace dxgk;

namespace {

u8* frame_mapping() {
    static u8* at = [] {
        void* p = mmap(nullptr, kFrameSize, PROT_READ | PROT_WRITE, MAP_SHARED, kFrameFd, 0);
        if (p == MAP_FAILED) fatal("cannot map the frame buffer");
        return static_cast<u8*>(p);
    }();
    return at;
}
u32* frame_buffer() { return reinterpret_cast<u32*>(frame_mapping() + kFrameHeader); }
u32* hdr_shadow_buffer() {
    // Upper portion of kFrameFd (offset 32 MiB, ~24 MiB room): stores the raw unmodified R10G10B10A2 PQ plane
    // for zero-CPU GPU two-plane compositing in w10m-screen.
    return reinterpret_cast<u32*>(frame_mapping() + kHdrPlaneOffset);
}
bool hdr_shadow_fits(u32 stride, i32 h) { return stride > 0 && h > 0 && u64(stride) * u64(h) <= (24u << 20); }
std::atomic<u32>& frame_format() { return *reinterpret_cast<std::atomic<u32>*>(frame_mapping() + 24); }
std::atomic<u64>& last_hdr_direct_100ns() { return *reinterpret_cast<std::atomic<u64>*>(frame_mapping() + 32); }

struct HdrMeta {
    u32 active;
    u32 w;
    u32 h;
    u32 stride;
    i32 dst[4];
    u32 occ_count;
    i32 occ[kHdrMaxOccluders][4];
    u32 pid;
};
HdrMeta& hdr_meta() { return *reinterpret_cast<HdrMeta*>(frame_mapping() + kHdrMetaOffset); }

// The refreshes of the display are counted by the performance counter: so many a second as g_config.refresh_rate says,
// number n at time_of(n). (The products have room for 244 years at 240 Hz.)
constexpr u64 kSecond = 10'000'000;
u64 refresh_count(u64 t) { return t * g_config.refresh_rate / kSecond; }
u32 refresh_at(u64 t) { return static_cast<u32>(refresh_count(t)); }
u64 time_of(u64 n) { return (n * kSecond + g_config.refresh_rate - 1) / g_config.refresh_rate; }

// The vertical blank as an event of this process. The window manager says with SetSyncRefreshCountWaitTarget for which
// refresh it waits, and is woken at that one. Until it does so for the first time there is an event for each.
struct Clock {
    std::mutex mu;
    std::condition_variable cv;
    std::shared_ptr<pn::Event> event = std::make_shared<pn::Event>(false, false);
    u32 target = 0;
    bool targets = false, waited_for = true;

    // From here on under mu.
    // Flips that wait for their refresh, and the last one that had it: {present count, refresh, time}.
    struct Shown {
        u32 count = 0, refresh = 0;
        u64 time = 0;
    } shown;
    std::vector<Shown> coming;
    void go_on(u32 now) {
        while (!coming.empty() && static_cast<i32>(now - coming.front().refresh) >= 0) {
            shown = coming.front();
            coming.erase(coming.begin());
        }
    }

    [[noreturn]] void run() {
        block_signals();
        std::unique_lock lk(mu);
        for (;;) {
            if (!waited_for) {
                cv.wait(lk);
                continue;
            }
            u64 now = interrupt_time_100ns();
            u32 refresh = refresh_at(now), wanted = targets ? target : refresh + 1;
            if (targets && static_cast<i32>(refresh - wanted) >= 0) {
                waited_for = false;
                lk.unlock();
                {
                    std::lock_guard all_waits(wait_mutex());
                    event->set(true);
                }
                lk.lock();
                continue;
            }
            u64 at = time_of(refresh_count(now) + (wanted - refresh));
            bool changed = cv.wait_for(lk, std::chrono::nanoseconds((at - now) * 100)) == std::cv_status::no_timeout;
            if (targets || changed) continue;
            lk.unlock();
            {
                std::lock_guard all_waits(wait_mutex());
                event->set(true);
            }
            lk.lock();
        }
    }
};
Clock& display_clock() {
    static Clock* clock = [] {
        auto* c = new Clock;
        std::thread([c] { c->run(); }).detach();
        return c;
    }();
    return *clock;
}

// POCKETNT_FLIPSTATS=1: every two seconds a line about the flips of that time, for measuring what composing costs:
// how many, the time between them, how many pixels changed, the time copying took, and the processor time of the whole
// process (all threads: the compositor and WARP).
struct FlipStats {
    bool on = std::getenv("POCKETNT_FLIPSTATS") != nullptr;
    std::mutex mu;
    u64 begin = 0, last = 0, longest = 0, copying = 0, pixels = 0, cpu = 0;
    u32 n = 0;
    static u64 cpu_now() {
        rusage u{};
        getrusage(RUSAGE_SELF, &u);
        return (u64(u.ru_utime.tv_sec) + u64(u.ru_stime.tv_sec)) * 1000000 + u64(u.ru_utime.tv_usec) + u64(u.ru_stime.tv_usec);
    }
    void add(u64 start, u64 end, u64 changed, size_t parts, Rect all) {
        std::lock_guard lk(mu);
        if (!begin) {
            begin = last = end;
            cpu = cpu_now();
            return;
        }
        ++n;
        longest = std::max(longest, end - last);
        last = end;
        copying += end - start;
        pixels += changed;
        if (end - begin < 2 * kSecond) return;
        u64 c = cpu_now(), span = end - begin;
        logf("[scanout] %.1f s: %u flips (%.1f/s), %.1f ms apart on average, at most %.1f ms; %.2f Mpixels changed and %.2f ms "
             "copying per flip; processor %.0f%% (%.1f ms per flip); the last flip %zu parts in %d,%d,%d,%d",
             span / 1e7, n, n * 1e7 / span, span / 1e4 / n, longest / 1e4, pixels / 1e6 / n, copying / 1e4 / n,
             (c - cpu) * 100.0 / (span / 10.0), (c - cpu) / 1e3 / n, parts, all.left, all.top, all.right, all.bottom);
        begin = end, cpu = c, n = 0, longest = copying = pixels = 0;
    }
};
FlipStats& flip_stats() {
    static FlipStats s;
    return s;
}

}  // namespace

bool flip(const u8* pixels, u32 pitch, i32 w, i32 h, const std::vector<Rect>& parts, bool rgba, u32 count, u32 format) {
    if (w != screen_w() || h != screen_h()) {
        PN_INFO("[display] a picture of %dx%d for a screen of %dx%d", w, h, screen_w(), screen_h());
        return false;
    }
    const u64 now = interrupt_time_100ns();
    // Two-plane GPU HDR10 path: when an HDR10 swap chain is updating hdr_shadow_buffer(), write only
    // its real win32k destination rect and occluding windows into HdrMeta, and copy dwmcore's BGRA8
    // plane unmodified. w10m-screen composites both planes in OpenGL ES 3.0 with zero CPU PQ math.
    bool two_plane = false;
    if (g_config.hdr && format == kFrameFormatBgra8) {
        const u64 last = last_hdr_direct_100ns().load(std::memory_order_acquire);
        if (last && now >= last && (now - last) < 10'000'000 && hdr_meta().w > 0 && hdr_meta().h > 0) {
            two_plane = true;
            HdrMeta& m = hdr_meta();
            Rect dst{0, 0, w, h};
            Rect occ[kHdrMaxOccluders];
            u32 occ_n = 0;
            bool found_hdr = false;
            {
                UserGuard g;
                Window* hdr_w = nullptr;
                for (Window* k = desktop()->first_child(); k; k = k->next()) {
                    if (!k->visible() || k->destroying || (k->style() & WS_MINIMIZE)) continue;
                    const Rect kr = intersect(k->rect(), Rect{0, 0, w, h});
                    if (kr.empty()) continue;
                    if (m.pid && k->pid == m.pid) {
                        hdr_w = k;
                        found_hdr = true;
                        dst = kr;
                        break;
                    }
                    // On W10M, a UWP CoreWindow may be hosted inside an ApplicationFrameWindow owned by another process.
                    bool matched_child = false;
                    for (Window* ch = k->first_child(); ch; ch = ch->next()) {
                        if (!ch->visible() || ch->destroying || (ch->style() & WS_MINIMIZE)) continue;
                        if (m.pid && ch->pid == m.pid) {
                            const Rect cr = intersect(ch->rect(), Rect{0, 0, w, h});
                            if (!cr.empty()) {
                                hdr_w = k;
                                found_hdr = true;
                                dst = cr;
                                matched_child = true;
                                break;
                            }
                        }
                    }
                    if (matched_child) break;
                    if (occ_n < kHdrMaxOccluders) occ[occ_n++] = kr;
                }
                if (!hdr_w) {
                    occ_n = 0;
                    // MinUser CoreWindows are not in desktop()->first_child(); reserve W10M's 48-epx navigation bar
                    // (width-scaled from 360 epx = 192 px on 1440x2560, matching dwmcore's CoreWindow height exactly).
                    const i32 nav_h = std::min(h / 4, w * 48 / 360);
                    dst = Rect{0, 0, w, std::max(1, h - nav_h)};
                } else {
                    u32 kept = 0;
                    for (u32 i = 0; i < occ_n; ++i) {
                        const Rect ir = intersect(occ[i], dst);
                        if (!ir.empty()) occ[kept++] = ir;
                    }
                    occ_n = kept;
                }
            }
            m.dst[0] = dst.left;
            m.dst[1] = dst.top;
            m.dst[2] = dst.right;
            m.dst[3] = dst.bottom;
            m.occ_count = occ_n;
            for (u32 i = 0; i < occ_n; ++i) {
                m.occ[i][0] = occ[i].left;
                m.occ[i][1] = occ[i].top;
                m.occ[i][2] = occ[i].right;
                m.occ[i][3] = occ[i].bottom;
            }
            m.active = 1;
            static i32 prev_dst[4] = {-1, -1, -1, -1};
            static u32 prev_occ = ~0u;
            if (prev_dst[0] != m.dst[0] || prev_dst[1] != m.dst[1] || prev_dst[2] != m.dst[2] || prev_dst[3] != m.dst[3] || prev_occ != occ_n) {
                logf("[display] two-plane HDR10 pid=%u found=%d dst=%d,%d,%d,%d occ=%u src=%ux%u screen=%dx%d",
                     m.pid, found_hdr ? 1 : 0, m.dst[0], m.dst[1], m.dst[2], m.dst[3], occ_n, m.w, m.h, w, h);
                std::copy(m.dst, m.dst + 4, prev_dst);
                prev_occ = occ_n;
            }
        }
    }
    const u32 out_fmt = two_plane ? kFrameFormatTwoPlaneHdr : format;
    const bool packed_direct = !rgba || format == kFrameFormatRgb10A2Pq;
    const bool fmt_changed = frame_format().exchange(out_fmt, std::memory_order_release) != out_fmt;
    if (fmt_changed) {
        PN_INFO("[display] scanout format changed to %u (%s)", out_fmt,
                out_fmt == kFrameFormatTwoPlaneHdr ? "two-plane HDR10+SDR" :
                out_fmt == kFrameFormatRgb10A2Pq ? "R10G10B10A2 BT.2020 PQ" : "BGRA8");
    }
    u32* to = frame_buffer();
    u64 started = flip_stats().on ? interrupt_time_100ns() : 0, changed = 0;
    Rect all;
    const std::vector<Rect> full_rect{{0, 0, w, h}};
    for (Rect r : (fmt_changed ? full_rect : parts)) {
        r = intersect(r, Rect{0, 0, w, h});
        if (r.empty()) continue;
        all = unite(all, r);
        changed += u64(r.right - r.left) * u64(r.bottom - r.top);
        if (packed_direct && r.width() == w && pitch == u32(w) * 4) {  // in one piece: half the time of row by row (docs/research/07-graphics.md, 4)
            std::memcpy(to + size_t(r.top) * size_t(w), pixels + u64(r.top) * pitch, size_t(r.height()) * pitch);
            continue;
        }
        for (i32 y = r.top; y < r.bottom; ++y) {
            const u32* in = reinterpret_cast<const u32*>(pixels + u64(y) * pitch);
            u32* out = to + size_t(y) * size_t(w);
            if (packed_direct) std::copy(in + r.left, in + r.right, out + r.left);
            else
                for (i32 x = r.left; x < r.right; ++x) out[x] = (in[x] & 0xFF00FF00) | (in[x] >> 16 & 0xFF) | (in[x] & 0xFF) << 16;
        }
    }
    {
        UserGuard g;
        display().dirty = unite(display().dirty, all);
        ++display().flips;
    }
    display().ev.notify_all();
    if (started) flip_stats().add(started, interrupt_time_100ns(), changed, parts.size(), all);
    auto& c = display_clock();
    std::lock_guard lk(c.mu);
    c.go_on(refresh_at(now));
    c.coming.push_back({count, refresh_at(now) + 1, time_of(refresh_count(now) + 1)});
    return true;
}

void flip_hdr_direct(const u8* pixels, u32 pitch, i32 w, i32 h, u32 hdr_pid) {
    if (!pixels || w <= 0 || h <= 0 || pitch < u32(w) * 4) return;
    const u32 stride = u32(w) * 4;
    if (!hdr_shadow_fits(stride, h)) return;
    u8* shadow = reinterpret_cast<u8*>(hdr_shadow_buffer());
    if (pitch == stride) {
        std::memcpy(shadow, pixels, size_t(h) * stride);
    } else {
        for (i32 y = 0; y < h; ++y) {
            std::memcpy(shadow + size_t(y) * stride, pixels + u64(y) * pitch, stride);
        }
    }
    HdrMeta& m = hdr_meta();
    m.w = u32(w);
    m.h = u32(h);
    m.stride = stride;
    m.pid = hdr_pid;
    last_hdr_direct_100ns().store(interrupt_time_100ns(), std::memory_order_release);
}

// D3DKMT_DEVICEPRESENT_STATE_DWM {source, present count@8, its refresh@0xC, its time@0x10, last refresh@0x18, its time@0x20,
// a duration of its own@0x28}
void flip_statistics(u64 at) {
    auto& c = display_clock();
    std::lock_guard lk(c.mu);
    u64 now = interrupt_time_100ns();
    u32 refresh = refresh_at(now);
    c.go_on(refresh);
    *gp<u32>(at + 8) = c.shown.count;
    *gp<u32>(at + 0xC) = c.shown.refresh;
    *gp<u64>(at + 0x10) = c.shown.time;
    *gp<u32>(at + 0x18) = refresh;
    *gp<u64>(at + 0x20) = time_of(refresh_count(now));
    *gp<u32>(at + 0x28) = 0;
}

// D3DKMT_GETVERTICALBLANKEVENT {hAdapter, hDevice, source, event*@0x10}
NTSYS(NtGdiDdDDIGetDWMVerticalBlankEvent) {
    u64 p = c.arg(0);
    if (!p || !*gp<u64>(p + 0x10) || !is_adapter(*gp<u32>(p))) return st::INVALID_PARAMETER;
    *gp<u64>(*gp<u64>(p + 0x10)) = handles().insert(display_clock().event, 0x1F0003);
    return st::SUCCESS;
}
// D3DKMT_WAITFORVERTICALBLANKEVENT {hAdapter, hDevice, source}: returns at the next refresh. An app that has a thread for
// its frames waits like this (IDXGIOutput::WaitForVBlank).
NTSYS(NtGdiDdDDIWaitForVerticalBlankEvent) {
    const u64 p = c.arg(0);
    if (!p || !is_adapter(*gp<u32>(p))) return st::INVALID_PARAMETER;
    const u64 now = interrupt_time_100ns();
    std::this_thread::sleep_for(std::chrono::nanoseconds((time_of(refresh_count(now) + 1) - now) * 100));
    return st::SUCCESS;
}
// D3DKMT_GETSCANLINE {hAdapter, source, in the vertical blank:8 @8 out, line@0xC out}: Direct3D 9 asks until the picture is
// where it wants to present. There is no such beam: the display's clock tells. The blank, the first part of a refresh, is
// when the event above comes.
NTSYS(NtGdiDdDDIGetScanLine) {
    const u64 p = c.arg(0);
    if (!p || !is_adapter(*gp<u32>(p))) return st::INVALID_PARAMETER;
    const u64 now = interrupt_time_100ns(), n = refresh_count(now), begun = time_of(n);
    const u64 height = u64(screen_h()), blank = height / 24 + 1;
    const u64 line = (now - begun) * (height + blank) / (time_of(n + 1) - begun);
    *gp<u8>(p + 8) = line < blank;
    *gp<u32>(p + 0xC) = static_cast<u32>(line < blank ? 0 : line - blank);
    return st::SUCCESS;
}
// D3DKMT_SETSYNCREFRESHCOUNTWAITTARGET {hAdapter, hDevice, source, refresh}
NTSYS(NtGdiDdDDISetSyncRefreshCountWaitTarget) {
    u64 p = c.arg(0);
    if (!p || !is_adapter(*gp<u32>(p))) return st::INVALID_PARAMETER;
    auto& k = display_clock();
    {
        std::lock_guard all_waits(wait_mutex());
        k.event->set(false);  // left from a refresh before
    }
    {
        std::lock_guard lk(k.mu);
        k.target = *gp<u32>(p + 0xC);
        k.targets = k.waited_for = true;
    }
    k.cv.notify_one();
    return st::SUCCESS;
}

// D3DKMT_SETVIDPNSOURCEOWNER {hDevice, types*, sources*, count}, D3DKMT_CHECKVIDPNEXCLUSIVEOWNERSHIP {hAdapter, source}
// and D3DKMT_CHECKMONITORPOWERSTATE {hAdapter, source}. The window manager is the only one who takes the display, and
// the display is always on.
static NTSTATUS for_device(u64 p) { return p && find(*gp<u32>(p), Object::Device) ? st::SUCCESS : st::INVALID_PARAMETER; }
NTSYS(NtGdiDdDDISetVidPnSourceOwner) { return for_device(c.arg(0)); }
NTSYS(NtGdiDdDDISetVidPnSourceOwner1) { return for_device(c.arg(0)); }
// D3DKMT_SETDISPLAYMODE {hDevice, primary allocation, ...}: there is one mode (NtUserEnumDisplaySettings).
NTSYS(NtGdiDdDDISetDisplayMode) { return for_device(c.arg(0)); }
NTSYS(NtGdiDdDDICheckVidPnExclusiveOwnership) { return c.arg(0) && is_adapter(*gp<u32>(c.arg(0))) ? st::SUCCESS : st::INVALID_PARAMETER; }
NTSYS(NtGdiDdDDICheckMonitorPowerState) { return c.arg(0) && is_adapter(*gp<u32>(c.arg(0))) ? st::SUCCESS : st::INVALID_PARAMETER; }

// The window manager gives the display the pointer's place and picture, for a cursor that the hardware draws over the
// picture. The phone shows no pointer: taken and dropped.
NTSYS(NtHWCursorUpdatePointer) { return st::SUCCESS; }

// (process that was in front, process that is now, monitor), from the window manager. win32kmin.sys counts for how long
// each app is used, and keeps the process for IsProcessForeground, which nothing here has asked for so far. A BOOL.
NTSYS(NtCompositorNotifyForegroundChanged) { return 1; }

// {hDevice, YieldPercentage}: how much of its time slice a device gives up when it waits on the GPU. One engine, which
// nobody shares: nothing.
NTSYS(NtGdiDdDDIGetYieldPercentage) {
    if (NTSTATUS s = for_device(c.arg(0)); !nt_success(s)) return s;
    gp<u32>(c.arg(0))[1] = 0;
    return st::SUCCESS;
}

// D3DKMT_GETDISPLAYMODELIST {hAdapter, source, D3DKMT_DISPLAYMODE* list@8, count@0x10}: the panel's one mode. Without
// a list the count is told; a list that is too short gets the count and BUFFER_TOO_SMALL. D3DKMT_DISPLAYMODE (44 bytes):
// {width, height, D3DDDIFORMAT, rate, rate as a fraction, scan line order, rotation, fixed output, flags, more flags} (that
// dxgi.dll counts 44 is in its code, 0x55AD8; the last four bytes say stereo, and a program then gets no mode). It makes
// DXGI_MODE_DESC of them; UIXRender looks for the first one in B8G8R8A8_UNORM (D3DDDIFMT_A8R8G8B8), else R8G8B8A8_UNORM.
NTSYS(NtGdiDdDDIGetDisplayModeList) {
    u64 p = c.arg(0);
    if (!p || !is_adapter(*gp<u32>(p)) || gp<u32>(p)[1] != 0) return st::INVALID_PARAMETER;
    constexpr u32 kA8R8G8B8 = 21, kA2B10G10R10 = 31, kProgressive = 1, kIdentity = 1, kValidatedAgainstMonitor = 1;
    const u32 modes = g_config.hdr ? 2 : 1;
    u64 list = *gp<u64>(p + 8);
    u32& count = *gp<u32>(p + 0x10);
    if (!list) {
        count = modes;
        return st::SUCCESS;
    }
    if (count < modes) {
        count = modes;
        return st::BUFFER_TOO_SMALL;
    }
    u32* m = gp<u32>(list);
    const u32 rate = g_config.refresh_rate;
    // Keep BGRA8 first so UIXRender (which picks the first B8G8R8A8_UNORM mode) remains happy while dwmcore also sees 10-bit.
    const u32 mode8[11] = {u32(screen_w()), u32(screen_h()), kA8R8G8B8, rate, rate, 1, kProgressive, kIdentity, 0,
                           kValidatedAgainstMonitor, 0};
    std::copy(mode8, mode8 + 11, m);
    if (g_config.hdr) {
        const u32 mode10[11] = {u32(screen_w()), u32(screen_h()), kA2B10G10R10, rate, rate, 1, kProgressive, kIdentity, 0,
                                kValidatedAgainstMonitor, 0};
        std::copy(mode10, mode10 + 11, m + 11);
    }
    count = modes;
    return st::SUCCESS;
}

}  // namespace pn::win32k
