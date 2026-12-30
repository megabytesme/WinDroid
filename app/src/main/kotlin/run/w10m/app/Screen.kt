package run.w10m.app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.util.Log
import android.view.Display
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/** Whether the display advertises HDR10 support. */
@Suppress("DEPRECATION")
internal fun supportsHdr10(context: Context, display: Display?): Boolean {
    val d = display ?: context.getSystemService(DisplayManager::class.java)?.getDisplay(Display.DEFAULT_DISPLAY)
    if (d == null) {
        Log.i("W10M.hdr", "supportsHdr10=false display=null")
        return false
    }
    val hdr10 = Display.HdrCapabilities.HDR_TYPE_HDR10
    val capTypes = d.hdrCapabilities?.supportedHdrTypes
    val modeTypes = if (Build.VERSION.SDK_INT >= 34) d.mode?.supportedHdrTypes else null
    val anyModeHdr10 = if (Build.VERSION.SDK_INT >= 34) {
        d.supportedModes.any { it.supportedHdrTypes.contains(hdr10) }
    } else {
        false
    }
    val supported = (modeTypes?.contains(hdr10) == true) ||
        (capTypes?.contains(hdr10) == true) ||
        anyModeHdr10
    Log.i(
        "W10M.hdr",
        "supportsHdr10=$supported src=${if (display != null) "activity" else "dm"} isHdr=${d.isHdr} modeTypes=${modeTypes?.contentToString()} capTypes=${capTypes?.contentToString()} anyModeHdr10=$anyModeHdr10",
    )
    return supported
}

/** Shows the kernel's screen and gives it the touches. */
class Screen(context: Context) : SurfaceView(context), SurfaceHolder.Callback {
    /** Whether the view is there to be drawn on. */
    var onSeen: (Boolean) -> Unit = {}
    var onTouch: (ms: Long, fingers: List<String>) -> Unit = { _, _ -> }

    private val thread = HandlerThread("screen", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    /** The surface as `Native` knows it, 0 without one. Owned by `handler` thread for EGL thread affinity. */
    private var window = 0L
    @Volatile private var frame: Frame? = null
    @Volatile private var hdrRequested = false
    @Volatile private var currentSurface: Surface? = null
    /** What has changed since it was drawn last; empty: nothing, and nobody is about to draw. Its own lock. */
    private val changed = Rect()
    private val stats = Stats()

    init {
        // Keep the backing surface at 1440x2560 so view resizes while the picture is still do not blur it.
        holder.setFixedSize(Session.WIDTH, Session.HEIGHT)
        holder.setFormat(PixelFormat.RGBX_8888)
        holder.addCallback(this)
        isFocusable = true
    }

    /** Switches between opt-in 10-bit BT.2020 PQ HDR output and 8-bit SDR output. */
    fun setHdr(enabled: Boolean) {
        if (hdrRequested == enabled) return
        hdrRequested = enabled
        holder.setFormat(if (enabled) PixelFormat.RGBA_1010102 else PixelFormat.RGBX_8888)
        val surface = currentSurface ?: return
        if (!surface.isValid) return
        handler.post {
            if (window != 0L) Native.close(window)
            window = Native.open(surface, enabled)
            frame?.let(::show)
        }
    }

    /** The frame is new, or this part of it has changed. From any thread; changes that come faster than the display are drawn once. */
    fun show(f: Frame, part: Rect? = null) {
        frame = f
        synchronized(changed) {
            val idle = changed.isEmpty
            if (part == null) changed.set(0, 0, f.width, f.height) else changed.union(part)
            if (idle && !changed.isEmpty) handler.post(::draw)
        }
    }

    /** As large as the parent allows in the shape of the phone's screen. */
    override fun onMeasure(widthSpec: Int, heightSpec: Int) {
        val (w, h) = MeasureSpec.getSize(widthSpec) to MeasureSpec.getSize(heightSpec)
        val scale = minOf(w.toFloat() / Session.WIDTH, h.toFloat() / Session.HEIGHT)
        setMeasuredDimension((Session.WIDTH * scale).roundToInt(), (Session.HEIGHT * scale).roundToInt())
    }

    private fun draw() {
        val part = synchronized(changed) { Rect(changed).also { changed.setEmpty() } }
        val f = frame ?: return
        if (window == 0L) return
        val began = System.nanoTime()
        val copying = Native.draw(window, f.memory, f.full, f.stride, f.width, f.height, part.left, part.top, part.right, part.bottom, f.format)
        if (copying >= 0) stats.add(copying, System.nanoTime() - began)
    }

    override fun surfaceCreated(h: SurfaceHolder) {
        val surface = h.surface
        currentSurface = surface
        val hdr = hdrRequested
        val done = CountDownLatch(1)
        handler.post {
            if (window != 0L) Native.close(window)
            window = Native.open(surface, hdr)
            done.countDown()
        }
        done.await(2, TimeUnit.SECONDS)
    }

    override fun surfaceChanged(h: SurfaceHolder, format: Int, width: Int, height: Int) {
        currentSurface = h.surface
        onSeen(true)
        frame?.let(::show)
    }

    override fun surfaceDestroyed(h: SurfaceHolder) {
        currentSurface = null
        val done = CountDownLatch(1)
        handler.post {
            if (window != 0L) Native.close(window)
            window = 0L
            done.countDown()
        }
        done.await(2, TimeUnit.SECONDS)
        onSeen(false)
    }

    /** Every finger that is down is named each time, with what has become of it; Windows takes ten. */
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val f = frame ?: return true
        val changed = when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> 'd'
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> 'u'
            MotionEvent.ACTION_MOVE -> 'm'
            MotionEvent.ACTION_CANCEL -> 'c'
            else -> return true
        }
        onTouch(e.eventTime, (0 until minOf(e.pointerCount, 10)).map { i ->
            val state = if (changed == 'c' || i == e.actionIndex) changed else 'm'
            val x = (e.getX(i) * f.width / width).toInt().coerceIn(0, f.width - 1)
            val y = (e.getY(i) * f.height / height).toInt().coerceIn(0, f.height - 1)
            "${e.getPointerId(i)} $state $x $y"
        })
        return true
    }

    fun release() {
        thread.quitSafely()
    }
}

/** crates/w10m-screen */
internal object Native {
    init {
        System.loadLibrary("w10mscreen")
    }

    /** 0 if the surface is gone. Falls back to 8-bit SDR if [hdr] is unavailable. */
    @JvmStatic external fun open(surface: Surface, hdr: Boolean): Long

    @JvmStatic external fun close(window: Long)

    /** Shows a part of the picture. Gives the microseconds that uploading/copying took, or less than 0 if the window is not there. */
    @JvmStatic external fun draw(window: Long, picture: ByteBuffer, full: ByteBuffer, stride: Int, width: Int, height: Int, left: Int, top: Int, right: Int, bottom: Int, format: Int): Int
}

/** What drawing costs, in the log every two seconds: `adb shell setprop log.tag.W10M.frames DEBUG`. */
private class Stats {
    private var since = System.nanoTime()
    private var copying = 0L // microseconds
    private var longest = 0
    private var all = 0L
    private var count = 0

    fun add(us: Int, ns: Long) {
        count++
        copying += us
        longest = maxOf(longest, us)
        all += ns
        val now = System.nanoTime()
        if (now - since < 2_000_000_000) return
        if (Log.isLoggable(TAG, Log.DEBUG)) {
            Log.d(TAG, "%.1f frames a second; copying %.2f ms each, %.2f at most; with waiting for a buffer %.2f".format(count * 1e9 / (now - since), copying / 1e3 / count, longest / 1e3, all / 1e6 / count))
        }
        since = now
        copying = 0
        longest = 0
        all = 0
        count = 0
    }

    private companion object {
        const val TAG = "W10M.frames"
    }
}
