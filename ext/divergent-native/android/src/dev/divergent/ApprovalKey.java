package dev.divergent;

import android.app.KeyguardManager;
import android.content.Context;
import android.hardware.biometrics.BiometricManager.Authenticators;
import android.hardware.biometrics.BiometricPrompt;
import android.os.Build;
import android.os.CancellationSignal;
import android.os.Handler;
import android.os.Looper;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyInfo;
import android.security.keystore.KeyPermanentlyInvalidatedException;
import android.security.keystore.KeyProperties;
import android.security.keystore.StrongBoxUnavailableException;
import android.util.Log;
import java.math.BigInteger;
import java.security.GeneralSecurityException;
import java.security.InvalidKeyException;
import java.security.KeyFactory;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.PrivateKey;
import java.security.ProviderException;
import java.security.Signature;
import java.security.cert.Certificate;
import java.security.interfaces.ECPublicKey;
import java.security.spec.ECGenParameterSpec;

/**
 * This device's approval key (docs/architecture/devices.md "Signed approvals"; src/space/approver.rs): made in the
 * Keystore, which never gives it out and has the screen lock or a fingerprint confirmed for each signature. It is Java
 * since the system's prompt answers through an abstract class, which Rust can't define.
 */
public final class ApprovalKey {
    /** What came of a signature: the signature, or why there is none, or neither when the user cancelled. */
    public interface Listener {
        void done(byte[] signature, String error);
    }

    /** What the app says in the user's language: src/space/approver.rs has them too. */
    public static final String NO_LOCK = "no-lock";
    public static final String GONE = "gone";

    private static final String TAG = "divergent";
    private static final String STORE = "AndroidKeyStore";
    private static final String ALIAS = "dev.divergent.app.space-approval-key";
    /** Android 10 and before confirm no screen lock for one use of a key: it can be used this long after one. */
    private static final int SECONDS = 5;

    private ApprovalKey() {}

    /** Whether the system confirms the screen lock for each use of a key; before, the app asks for it and signs then. */
    public static boolean perUse() {
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.R;
    }

    /** Makes the key anew, in place of one there was. Returns null, or why it couldn't. */
    public static String make(Context context) {
        if (!context.getSystemService(KeyguardManager.class).isDeviceSecure()) return NO_LOCK;
        try {
            delete();
            boolean made = false;
            // A separate secure chip, where the phone has one; else its processor's secure part.
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                try {
                    generate(true);
                    made = true;
                } catch (StrongBoxUnavailableException e) {
                    Log.i(TAG, "approval key: no StrongBox here");
                } catch (ProviderException e) {
                    Log.w(TAG, "approval key: the StrongBox failed", e);
                }
            }
            if (!made) generate(false);
            Log.i(TAG, "approval key: made in " + place());
            return null;
        } catch (GeneralSecurityException | java.io.IOException | RuntimeException e) {
            Log.w(TAG, "approval key: not made", e);
            return String.valueOf(e.getMessage());
        }
    }

    @SuppressWarnings("deprecation") // What Android 10 and before have.
    private static void generate(boolean strongBox) throws GeneralSecurityException {
        KeyGenParameterSpec.Builder spec = new KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_SIGN)
                .setAlgorithmParameterSpec(new ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setUserAuthenticationRequired(true);
        if (perUse()) spec.setUserAuthenticationParameters(0, KeyProperties.AUTH_BIOMETRIC_STRONG | KeyProperties.AUTH_DEVICE_CREDENTIAL);
        else spec.setUserAuthenticationValidityDurationSeconds(SECONDS);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) spec.setIsStrongBoxBacked(strongBox).setUnlockedDeviceRequired(true);
        KeyPairGenerator generator = KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, STORE);
        generator.initialize(spec.build());
        generator.generateKeyPair();
    }

    private static KeyStore store() throws GeneralSecurityException, java.io.IOException {
        KeyStore store = KeyStore.getInstance(STORE);
        store.load(null);
        return store;
    }

    /** Where the key is, for the log. */
    @SuppressWarnings("deprecation") // What Android 11 and before have.
    private static String place() throws GeneralSecurityException, java.io.IOException {
        PrivateKey key = (PrivateKey) store().getKey(ALIAS, null);
        KeyInfo info = KeyFactory.getInstance(key.getAlgorithm(), STORE).getKeySpec(key, KeyInfo.class);
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return info.isInsideSecureHardware() ? "secure hardware" : "software";
        switch (info.getSecurityLevel()) {
            case KeyProperties.SECURITY_LEVEL_STRONGBOX:
                return "StrongBox";
            case KeyProperties.SECURITY_LEVEL_TRUSTED_ENVIRONMENT:
                return "the trusted environment";
            case KeyProperties.SECURITY_LEVEL_UNKNOWN_SECURE:
                return "secure hardware";
            default:
                return "software";
        }
    }

    /** The public key as an uncompressed point (SEC1), or null when there is no key. */
    public static byte[] publicKey() {
        try {
            Certificate certificate = store().getCertificate(ALIAS);
            if (certificate == null) return null;
            ECPublicKey key = (ECPublicKey) certificate.getPublicKey();
            byte[] point = new byte[65];
            point[0] = 4;
            put(key.getW().getAffineX(), point, 1);
            put(key.getW().getAffineY(), point, 33);
            return point;
        } catch (GeneralSecurityException | java.io.IOException | RuntimeException e) {
            Log.w(TAG, "approval key: not read", e);
            return null;
        }
    }

    /** The number as 32 bytes: its own may have a sign's zero before them, or be fewer. */
    private static void put(BigInteger number, byte[] into, int at) {
        byte[] bytes = number.toByteArray();
        int count = Math.min(bytes.length, 32);
        System.arraycopy(bytes, bytes.length - count, into, at + 32 - count, count);
    }

    /** Leaving the space deletes it. */
    public static void delete() {
        try {
            store().deleteEntry(ALIAS);
        } catch (GeneralSecurityException | java.io.IOException e) {
            Log.w(TAG, "approval key: not deleted", e);
        }
    }

    /**
     * Signs {@code bytes} (ECDSA P-256, SHA-256, DER) once the owner confirmed it on the system's prompt, which says
     * {@code reason}. Where the key isn't {@link #perUse}, the owner did just before. Any thread; answers on another.
     */
    public static void sign(Context context, byte[] bytes, String title, String reason, Listener listener) {
        Signature signature;
        try {
            PrivateKey key = (PrivateKey) store().getKey(ALIAS, null);
            if (key == null) {
                listener.done(null, GONE);
                return;
            }
            signature = Signature.getInstance("SHA256withECDSA");
            signature.initSign(key);
            if (!perUse()) {
                finish(signature, bytes, listener);
                return;
            }
        } catch (KeyPermanentlyInvalidatedException e) {
            // The screen lock was turned off since.
            listener.done(null, GONE);
            return;
        } catch (GeneralSecurityException | java.io.IOException | RuntimeException e) {
            failed(e, listener);
            return;
        }
        new Handler(Looper.getMainLooper()).post(() -> {
            try {
                ask(context, signature, bytes, title, reason, listener);
            } catch (RuntimeException e) {
                failed(e, listener);
            }
        });
    }

    private static void ask(Context context, Signature signature, byte[] bytes, String title, String reason, Listener listener) {
        BiometricPrompt prompt = new BiometricPrompt.Builder(context)
                .setTitle(title)
                .setDescription(reason)
                .setAllowedAuthenticators(Authenticators.BIOMETRIC_STRONG | Authenticators.DEVICE_CREDENTIAL)
                .build();
        prompt.authenticate(new BiometricPrompt.CryptoObject(signature), new CancellationSignal(), context.getMainExecutor(), new BiometricPrompt.AuthenticationCallback() {
            @Override
            public void onAuthenticationSucceeded(BiometricPrompt.AuthenticationResult result) {
                finish(result.getCryptoObject().getSignature(), bytes, listener);
            }

            @Override
            public void onAuthenticationError(int code, CharSequence message) {
                switch (code) {
                    case BiometricPrompt.BIOMETRIC_ERROR_USER_CANCELED:
                    case BiometricPrompt.BIOMETRIC_ERROR_CANCELED:
                    case BiometricPrompt.BIOMETRIC_ERROR_TIMEOUT:
                        listener.done(null, null);
                        break;
                    case BiometricPrompt.BIOMETRIC_ERROR_NO_DEVICE_CREDENTIAL:
                        listener.done(null, GONE);
                        break;
                    default:
                        Log.w(TAG, "approval key: not authenticated (" + code + "): " + message);
                        listener.done(null, String.valueOf(message));
                }
            }
        });
    }

    private static void finish(Signature signature, byte[] bytes, Listener listener) {
        try {
            signature.update(bytes);
            listener.done(signature.sign(), null);
        } catch (GeneralSecurityException | RuntimeException e) {
            failed(e, listener);
        }
    }

    private static void failed(Exception e, Listener listener) {
        Log.w(TAG, "approval key: didn't sign", e);
        listener.done(null, String.valueOf(e.getMessage()));
    }
}
