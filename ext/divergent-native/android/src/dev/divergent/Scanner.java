package dev.divergent;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Size;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import java.nio.ByteBuffer;
import java.util.Arrays;

/**
 * The camera's picture for the pairing code scanner (src/scanner_android.rs), which reads the codes: this only shows the
 * picture, filling the view, and hands over the middle of each frame. The camera is on only while the view is on screen.
 * It is Java since the camera's callbacks are abstract classes, which Rust can't define.
 */
public final class Scanner extends TextureView implements TextureView.SurfaceTextureListener {
    /** What it tells, on any thread. */
    public interface Listener {
        /** {@code scanning}, {@code denied} or {@code unavailable}. */
        void state(String state);

        /** The brightness of the middle square of a frame, {@code side} by {@code side}. The next waits for this one. */
        void frame(byte[] luma, int side);
    }

    private static final String TAG = "divergent";
    /** Enough to read a dense code held at arm's length; more only takes longer. */
    private static final int LONGEST = 1920;
    private static final int SHORTEST = 1080;

    private final Listener listener;
    private final HandlerThread thread = new HandlerThread("divergent-scanner");
    private final Handler camera;

    /** The user lets the app use the camera. UI thread. */
    private boolean allowed;

    /** The picture's size and how the camera is turned in the device; null until a camera was opened. UI thread. */
    private Size shown;
    private int turned;

    // The camera thread's own.
    /** Where the picture goes while the camera should be on; null while it shouldn't. */
    private SurfaceTexture wanted;
    private boolean opening;
    private CameraDevice device;
    private ImageReader reader;
    private Surface surface;
    private byte[] luma = new byte[0];

    public Scanner(Context context, Listener listener) {
        super(context);
        this.listener = listener;
        thread.start();
        camera = new Handler(thread.getLooper());
        setSurfaceTextureListener(this);
    }

    /** The user lets the app use the camera. Any thread. */
    public void allow() {
        post(() -> {
            allowed = true;
            update();
        });
    }

    /** Lets go of the camera for good. UI thread. */
    public void release() {
        allowed = false;
        camera.post(this::close);
        thread.quitSafely();
    }

    /** Has the camera on while the view is on screen, and off otherwise. UI thread. */
    private void update() {
        SurfaceTexture texture = allowed && getWindowVisibility() == View.VISIBLE ? getSurfaceTexture() : null;
        camera.post(() -> {
            if (texture == null) close();
            else open(texture);
        });
    }

    @Override
    protected void onWindowVisibilityChanged(int visibility) {
        super.onWindowVisibilityChanged(visibility);
        update();
    }

    /** Another app may have taken the camera meanwhile. */
    @Override
    public void onWindowFocusChanged(boolean focused) {
        super.onWindowFocusChanged(focused);
        if (focused) update();
    }

    @Override
    public void onSurfaceTextureAvailable(SurfaceTexture texture, int width, int height) {
        fit();
        update();
    }

    @Override
    public void onSurfaceTextureSizeChanged(SurfaceTexture texture, int width, int height) {
        fit();
    }

    @Override
    public boolean onSurfaceTextureDestroyed(SurfaceTexture texture) {
        // The camera stops drawing on it first. Once the scanner is let go of, its thread has closed the camera already.
        boolean later = camera.post(() -> {
            close();
            texture.release();
        });
        return !later;
    }

    @Override
    public void onSurfaceTextureUpdated(SurfaceTexture texture) {}

    /** The picture fills the view, upright however the device is held: the system stretches it to the view, as it is with
     * the device upright. UI thread. */
    private void fit() {
        float width = getWidth(), height = getHeight();
        if (shown == null || width == 0 || height == 0 || getDisplay() == null) return;
        boolean across = turned % 180 != 0;
        float w = across ? shown.getHeight() : shown.getWidth(), h = across ? shown.getWidth() : shown.getHeight();
        int rotation = getDisplay().getRotation();
        boolean side = rotation == Surface.ROTATION_90 || rotation == Surface.ROTATION_270;
        float scale = Math.max(width / (side ? h : w), height / (side ? w : h));
        Matrix matrix = new Matrix();
        matrix.setScale(w * scale / width, h * scale / height, width / 2, height / 2);
        matrix.postRotate(-90 * rotation, width / 2, height / 2);
        setTransform(matrix);
    }

    // On the camera thread from here.

    private void open(SurfaceTexture texture) {
        if (wanted != null && wanted != texture) close();
        wanted = texture;
        if (opening || device != null) return;
        CameraManager manager = (CameraManager) getContext().getSystemService(Context.CAMERA_SERVICE);
        try {
            String id = back(manager);
            Size size = id == null ? null : size(manager.getCameraCharacteristics(id));
            if (size == null) {
                listener.state("unavailable");
                return;
            }
            Integer orientation = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SENSOR_ORIENTATION);
            boolean focuses = focuses(manager.getCameraCharacteristics(id));
            post(() -> {
                shown = size;
                turned = orientation == null ? 90 : orientation;
                fit();
            });
            opening = true;
            manager.openCamera(id, new Opened(size, focuses), camera);
        } catch (SecurityException e) {
            opening = false;
            listener.state("denied");
        } catch (CameraAccessException | RuntimeException e) {
            opening = false;
            failed(e);
        }
    }

    private void close() {
        wanted = null;
        stop();
    }

    private void stop() {
        if (device != null) device.close();
        if (reader != null) reader.close();
        if (surface != null) surface.release();
        device = null;
        reader = null;
        surface = null;
    }

    private void failed(Exception why) {
        Log.w(TAG, "scanner: no camera", why);
        boolean told = wanted != null;
        close();
        if (told) listener.state("unavailable");
    }

    /** The camera on the back, else any. */
    private static String back(CameraManager manager) throws CameraAccessException {
        String[] ids = manager.getCameraIdList();
        for (String id : ids) {
            Integer facing = manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraMetadata.LENS_FACING_BACK) return id;
        }
        return ids.length > 0 ? ids[0] : null;
    }

    /** The largest picture up to {@link #LONGEST} by {@link #SHORTEST} the camera both shows and hands over. */
    private static Size size(CameraCharacteristics about) {
        StreamConfigurationMap map = about.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        Size[] frames = map == null ? null : map.getOutputSizes(ImageFormat.YUV_420_888);
        Size[] pictures = map == null ? null : map.getOutputSizes(SurfaceTexture.class);
        if (frames == null || pictures == null) return null;
        Size best = null;
        for (Size size : frames) {
            if (size.getWidth() > LONGEST || size.getHeight() > SHORTEST || !Arrays.asList(pictures).contains(size)) continue;
            if (best == null || Math.min(size.getWidth(), size.getHeight()) > Math.min(best.getWidth(), best.getHeight())) best = size;
        }
        return best;
    }

    private static boolean focuses(CameraCharacteristics about) {
        int[] modes = about.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        if (modes == null) return false;
        for (int mode : modes) if (mode == CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE) return true;
        return false;
    }

    private void frame(ImageReader from) {
        if (from != reader) return;
        try (Image image = from.acquireLatestImage()) {
            if (image == null) return;
            int width = image.getWidth(), height = image.getHeight(), side = Math.min(width, height);
            Image.Plane plane = image.getPlanes()[0];
            ByteBuffer bytes = plane.getBuffer();
            int row = plane.getRowStride();
            if (luma.length != side * side) luma = new byte[side * side];
            for (int y = 0; y < side; y++) {
                bytes.position((y + (height - side) / 2) * row + (width - side) / 2);
                bytes.get(luma, y * side, side);
            }
            listener.frame(luma, side);
        } catch (RuntimeException e) {
            Log.w(TAG, "scanner: a frame was lost", e);
        }
    }

    private final class Opened extends CameraDevice.StateCallback {
        private final Size size;
        private final boolean focuses;

        Opened(Size size, boolean focuses) {
            this.size = size;
            this.focuses = focuses;
        }

        @Override
        @SuppressWarnings("deprecation") // What replaces it needs Android 9.
        public void onOpened(CameraDevice opened) {
            opening = false;
            if (wanted == null) {
                opened.close();
                return;
            }
            device = opened;
            try {
                wanted.setDefaultBufferSize(size.getWidth(), size.getHeight());
                surface = new Surface(wanted);
                reader = ImageReader.newInstance(size.getWidth(), size.getHeight(), ImageFormat.YUV_420_888, 2);
                reader.setOnImageAvailableListener(Scanner.this::frame, camera);
                CaptureRequest.Builder request = opened.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                request.addTarget(surface);
                request.addTarget(reader.getSurface());
                if (focuses) request.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                opened.createCaptureSession(Arrays.asList(surface, reader.getSurface()), new Ready(opened, request.build()), camera);
            } catch (CameraAccessException | RuntimeException e) {
                failed(e);
            }
        }

        /** Another app took the camera, or this one left the screen: it opens again once the view is looked at. */
        @Override
        public void onDisconnected(CameraDevice gone) {
            opening = false;
            gone.close();
            if (device == gone || device == null) close();
        }

        @Override
        public void onError(CameraDevice broken, int code) {
            opening = false;
            broken.close();
            if (device == broken || device == null) failed(new IllegalStateException("camera error " + code));
        }
    }

    private final class Ready extends CameraCaptureSession.StateCallback {
        private final CameraDevice of;
        private final CaptureRequest request;

        Ready(CameraDevice of, CaptureRequest request) {
            this.of = of;
            this.request = request;
        }

        @Override
        public void onConfigured(CameraCaptureSession session) {
            if (device != of) return;
            try {
                session.setRepeatingRequest(request, null, camera);
                listener.state("scanning");
            } catch (CameraAccessException | RuntimeException e) {
                failed(e);
            }
        }

        @Override
        public void onConfigureFailed(CameraCaptureSession session) {
            if (device == of) failed(new IllegalStateException("the camera refused the picture's size"));
        }
    }
}
