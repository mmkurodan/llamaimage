package com.micklab.llamaimage.npu;

import android.content.Context;
import android.os.Build;
import android.system.Os;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Android side of the NPU backend: downloads the small conversion assets (NpuAssets), builds the
 * model for a checkpoint on the device (NpuModelAssembler), and opens NpuPipeline with the QNN
 * HTP execution provider. Directories: assets + built models under the app's external files dir
 * (large), the compiled QNN context cache under the internal files dir.
 */
public final class NpuManager {

    public interface Status {
        void onStatus(String text);
    }

    private final Context ctx;

    public NpuManager(Context ctx) {
        this.ctx = ctx.getApplicationContext();
    }

    private File root() {
        File ext = ctx.getExternalFilesDir("npu");
        return ext != null ? ext : new File(ctx.getFilesDir(), "npu");
    }

    private File assetDir() {
        return new File(root(), "assets");
    }

    public File modelDir(String modelId) {
        return new File(root(), "models/" + modelId);
    }

    private File cacheDir(String modelId) {
        return new File(ctx.getFilesDir(), "npu-ctx/" + modelId);
    }

    /** True if this device has a Snapdragon (Qualcomm) SoC — the only place the HTP EP can work. */
    public static boolean deviceMayHaveHtp() {
        String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MANUFACTURER : "";
        String hw = (Build.HARDWARE + " " + Build.BOARD + " " + soc).toLowerCase(Locale.ROOT);
        return hw.contains("qcom") || hw.contains("qualcomm") || soc.equalsIgnoreCase("QTI");
    }

    /** The model for {@code modelId} was fully built from the checkpoint with {@code ckptSha}. */
    public boolean isBuilt(String modelId, String ckptSha) {
        File stamp = new File(modelDir(modelId), ".built");
        try {
            return stamp.isFile() && IoUtil.readString(stamp).equals(NpuAssets.VERSION + " " + ckptSha);
        } catch (IOException e) {
            return false;
        }
    }

    /** Downloads (if needed) and verifies the conversion assets. Blocking. */
    public void ensureAssets(Status status) throws IOException {
        File dir = assetDir();
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("作成できません: " + dir);
        for (Object[] f : NpuAssets.FILES) {
            String name = (String) f[0];
            long size = (Long) f[1];
            String sha = (String) f[2];
            File dst = new File(dir, name);
            if (dst.isFile() && dst.length() == size && sha.equals(sha256(dst))) continue;
            status.onStatus("NPU 用ファイルを取得中… " + name);
            File tmp = new File(dir, name + ".tmp");
            download(NpuAssets.BASE + name, tmp);
            if (tmp.length() != size || !sha.equals(sha256(tmp))) {
                tmp.delete();
                throw new IOException("NPU 用ファイルの検証に失敗しました: " + name);
            }
            if (dst.exists()) dst.delete();
            if (!tmp.renameTo(dst)) throw new IOException("配置できません: " + dst);
        }
    }

    /**
     * Builds the NPU model for {@code modelId} from {@code checkpoint} (an SD1.5 .safetensors with
     * SHA-256 {@code ckptSha}) unless already built. ~2 GB written. Blocking.
     */
    public void ensureBuilt(String modelId, File checkpoint, String ckptSha, Status status) throws IOException {
        if (isBuilt(modelId, ckptSha)) return;
        File out = modelDir(modelId);
        File stamp = new File(out, ".built");
        stamp.delete();
        deleteTree(cacheDir(modelId));   // compiled contexts belong to the old weights
        deleteTree(videoCacheRoot(modelId));
        File assets = assetDir();
        NpuModelAssembler.assemble(assets, "text_encoder", checkpoint, out,
                p -> status.onStatus("NPU 用に変換中（テキストエンコーダ） " + p + "%"));
        for (int i = 0; i < NpuPipeline.UNET_PARTS.length; i++) {
            String label = "UNet " + (i + 1) + "/" + NpuPipeline.UNET_PARTS.length;
            NpuModelAssembler.assemble(assets, NpuPipeline.UNET_PARTS[i], checkpoint, out,
                    p -> status.onStatus("NPU 用に変換中（" + label + "） " + p + "%"));
        }
        new File(out, "unet.onnx").delete();      // v1 single-file UNet, if this dir held one
        new File(out, "unet.weights").delete();
        for (String f : new String[]{"taesd_decoder.onnx", "taesd_encoder.onnx", "tokenizer_vocab.json",
                "tokenizer_merges.txt"}) {
            IoUtil.copy(new File(assets, f), new File(out, f));
        }
        IoUtil.writeString(stamp, NpuAssets.VERSION + " " + ckptSha);
    }

    /** Opens the pipeline on the HTP (compiles + caches the graphs on first use: minutes). */
    public NpuPipeline open(String modelId, NpuPipeline.Log log) throws IOException {
        return new NpuPipeline(modelDir(modelId), htpOptions(log), cacheDir(modelId), log);
    }

    private Map<String, String> htpOptions(NpuPipeline.Log log) {
        String libDir = ctx.getApplicationInfo().nativeLibraryDir;
        try {
            // FastRPC loads the HTP skel (libQnnHtpV**Skel.so, extracted from the APK) from here.
            Os.setenv("ADSP_LIBRARY_PATH", libDir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp", true);
        } catch (Exception e) {
            log.log("ADSP_LIBRARY_PATH を設定できません: " + e);
        }
        Map<String, String> qnn = new HashMap<>();
        qnn.put("backend_path", "libQnnHtp.so");
        qnn.put("htp_performance_mode", "burst");
        qnn.put("enable_htp_fp16_precision", "1");
        return qnn;
    }

    // ---- video (AnimateDiff-Lightning, experimental) -------------------------------------------

    private File videoAssetDir() {
        return new File(root(), "video-assets");
    }

    private File motionFile() {
        return new File(root(), "motion/" + NpuVideoAssets.MOTION_NAME);
    }

    /** Camera id -> the folder of one video build ("none" = no camera motion). */
    public static String videoKey(String cameraId) {
        return cameraId == null || cameraId.isEmpty() ? "none" : cameraId;
    }

    /** One video build per (model, camera): kept, so switching back needs no re-optimization. */
    private File videoDir(String modelId, String cameraId) {
        migrateVideo(modelId);
        return new File(modelDir(modelId), "video/" + videoKey(cameraId));
    }

    /** Compiled video contexts of every build of {@code modelId}. */
    private File videoCacheRoot(String modelId) {
        return new File(ctx.getFilesDir(), "npu-ctx-video/" + modelId);
    }

    /**
     * Compiled video contexts: NOT under {@link #cacheDir} (a DSP crash in the image path deletes
     * that, and the video compile takes a long time). One folder per camera.
     */
    private File videoCacheDir(String modelId, String cameraId) {
        migrateVideo(modelId);
        return new File(videoCacheRoot(modelId), videoKey(cameraId));
    }

    /**
     * Older layouts: models/<id>/video held ONE build (its stamp names the camera) and
     * npu-ctx-video/<id> (or npu-ctx/<id>/video) its contexts. Moved into the camera's folder.
     */
    private synchronized void migrateVideo(String modelId) {
        File vd = new File(modelDir(modelId), "video");
        File oldCtx = new File(cacheDir(modelId), "video");
        File root = videoCacheRoot(modelId);
        if (!root.exists() && oldCtx.isDirectory()) {
            root.getParentFile().mkdirs();
            if (!oldCtx.renameTo(root)) deleteTree(oldCtx);
        }
        File stamp = new File(vd, ".built");
        boolean flatBuild = false, flatCtx = false;
        File[] vk = vd.listFiles();
        if (vk != null) for (File f : vk) if (f.isFile()) flatBuild = true;
        File[] rk = root.listFiles();
        if (rk != null) for (File f : rk) if (f.isFile()) flatCtx = true;
        if (!flatBuild && !flatCtx) return;
        String key = "none";
        try {
            String st = stamp.isFile() ? IoUtil.readString(stamp) : "";
            int i = st.indexOf(" camera=");
            if (i >= 0) key = st.substring(i + 8).trim();
        } catch (IOException ignore) {
        }
        if (flatBuild) {
            File tmp = new File(modelDir(modelId), "video.old");
            deleteTree(tmp);
            if (vd.renameTo(tmp)) {
                vd.mkdirs();
                if (!tmp.renameTo(new File(vd, key))) deleteTree(tmp);
            } else {
                deleteTree(vd);
            }
        }
        if (flatCtx) {
            File tmp = new File(root.getParentFile(), root.getName() + ".old");
            deleteTree(tmp);
            if (root.renameTo(tmp)) {
                root.mkdirs();
                if (!tmp.renameTo(new File(root, key))) deleteTree(tmp);
            } else {
                deleteTree(root);
            }
        }
    }

    /** A built video set (model x camera) on the device, for the storage screen. */
    public static final class VideoBuild {
        public final String modelId, cameraKey;
        public final long weightBytes, contextBytes;
        public final boolean complete;

        VideoBuild(String modelId, String cameraKey, long weightBytes, long contextBytes, boolean complete) {
            this.modelId = modelId;
            this.cameraKey = cameraKey;
            this.weightBytes = weightBytes;
            this.contextBytes = contextBytes;
            this.complete = complete;
        }
    }

    /** Every video build (converted weights and/or compiled contexts) on the device. */
    public java.util.List<VideoBuild> videoBuilds() {
        java.util.List<VideoBuild> out = new java.util.ArrayList<>();
        java.util.Set<String> ids = new java.util.TreeSet<>();
        String[] a = new File(root(), "models").list();
        if (a != null) java.util.Collections.addAll(ids, a);
        String[] b = new File(ctx.getFilesDir(), "npu-ctx-video").list();
        if (b != null) java.util.Collections.addAll(ids, b);
        for (String id : ids) {
            migrateVideo(id);
            java.util.Set<String> keys = new java.util.TreeSet<>();
            String[] k1 = new File(modelDir(id), "video").list();
            if (k1 != null) java.util.Collections.addAll(keys, k1);
            String[] k2 = videoCacheRoot(id).list();
            if (k2 != null) java.util.Collections.addAll(keys, k2);
            for (String k : keys) {
                File w = new File(modelDir(id), "video/" + k), c = new File(videoCacheRoot(id), k);
                if (!w.isDirectory() && !c.isDirectory()) continue;
                out.add(new VideoBuild(id, k, treeBytes(w), treeBytes(c), new File(w, ".built").isFile()));
            }
        }
        return out;
    }

    /** Removes one video build (weights + compiled contexts). */
    public void deleteVideoBuild(String modelId, String cameraKey) {
        deleteTree(new File(modelDir(modelId), "video/" + cameraKey));
        deleteTree(new File(videoCacheRoot(modelId), cameraKey));
    }

    /** Converted image model (models/<id> without video) + its compiled contexts, in bytes. */
    public long imageBuildBytes(String modelId) {
        long n = 0;
        File[] kids = modelDir(modelId).listFiles();
        if (kids != null) for (File k : kids) if (!k.getName().equals("video")) n += treeBytes(k);
        return n + treeBytes(cacheDir(modelId));
    }

    /** Removes the converted image model of {@code modelId} (video builds kept). */
    public void deleteImageBuild(String modelId) {
        File[] kids = modelDir(modelId).listFiles();
        if (kids != null) for (File k : kids) if (!k.getName().equals("video")) deleteTree(k);
        deleteTree(cacheDir(modelId));
    }

    /** Model ids with a converted image model on the device. */
    public java.util.List<String> imageBuilds() {
        java.util.List<String> out = new java.util.ArrayList<>();
        String[] a = new File(root(), "models").list();
        if (a != null) for (String id : a) if (imageBuildBytes(id) > 0) out.add(id);
        java.util.Collections.sort(out);
        return out;
    }

    /** Shared downloads: motion module, camera LoRAs, templates (file name -> bytes). */
    public java.util.Map<String, Long> sharedFiles() {
        java.util.Map<String, Long> m = new java.util.TreeMap<>();
        m.put("NPU 共通テンプレート（画像）", treeBytes(assetDir()));
        m.put("動画テンプレート・モーションモジュール", treeBytes(videoAssetDir()) + treeBytes(new File(root(), "motion")));
        File[] l = new File(root(), "motion-lora").listFiles();
        if (l != null) for (File f : l) m.put("カメラの動き " + f.getName().replace(".safetensors", ""), f.length());
        return m;
    }

    /** Removes a camera motion LoRA download (fetched again when used). */
    public void deleteCameraLora(String cameraKey) {
        new File(root(), "motion-lora/" + cameraKey + ".safetensors").delete();
    }

    public long freeBytes() {
        return root().getUsableSpace();
    }

    public static long treeBytes(File f) {
        if (f.isFile()) return f.length();
        long n = 0;
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) n += treeBytes(k);
        return n;
    }

    /** Video templates (small) + the motion module (907 MB, Hugging Face). Blocking. */
    public void ensureVideoAssets(Status status) throws IOException {
        File dir = videoAssetDir();
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("作成できません: " + dir);
        java.util.Set<String> wanted = new java.util.HashSet<>();
        for (Object[] f : NpuVideoAssets.FILES) wanted.add((String) f[0]);
        File[] old = dir.listFiles();                      // parts of an older asset set
        if (old != null) for (File f : old) if (!wanted.contains(f.getName())) f.delete();
        for (Object[] f : NpuVideoAssets.FILES) {
            fetch(NpuVideoAssets.BASE + f[0], new File(dir, (String) f[0]), (Long) f[1], (String) f[2], status);
        }
        File m = motionFile();
        File md = m.getParentFile();
        if (md != null && !md.isDirectory() && !md.mkdirs()) throw new IOException("作成できません: " + md);
        File[] oldMotion = md == null ? null : md.listFiles();   // e.g. the 4-step file (900 MB)
        if (oldMotion != null) for (File f : oldMotion) if (!f.getName().startsWith(m.getName())) f.delete();
        fetch(NpuVideoAssets.MOTION_URL, m, NpuVideoAssets.MOTION_SIZE, NpuVideoAssets.MOTION_SHA256, status);
    }

    private void fetch(String url, File dst, long size, String sha, Status status) throws IOException {
        if (dst.isFile() && dst.length() == size && sha.equals(sha256(dst))) return;
        status.onStatus("動画用ファイルを取得中… " + dst.getName() + "（" + size / 1_000_000 + " MB）");
        File tmp = new File(dst.getParentFile(), dst.getName() + ".tmp");
        download(url, tmp, size, status, dst.getName());
        status.onStatus("検証中… " + dst.getName());
        if (tmp.length() != size || !sha.equals(sha256(tmp))) {
            tmp.delete();
            throw new IOException("ファイルの検証に失敗しました: " + dst.getName());
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) throw new IOException("配置できません: " + dst);
    }

    /** Builds the video UNet for {@code modelId} (checkpoint + motion module, ~2.6 GB). Blocking. */
    public void ensureVideoBuilt(String modelId, File checkpoint, String ckptSha, Status status) throws IOException {
        ensureVideoBuilt(modelId, checkpoint, ckptSha, "", status);
    }

    /** Is the video UNet for {@code modelId} built with camera motion {@code cameraId}? */
    public boolean isVideoBuilt(String modelId, String ckptSha, String cameraId) {
        try {
            File stamp = new File(videoDir(modelId, cameraId), ".built");
            return stamp.isFile() && IoUtil.readString(stamp).equals(videoStamp(ckptSha, cameraId));
        } catch (IOException e) {
            return false;
        }
    }

    private static String videoStamp(String ckptSha, String cameraId) {
        return NpuVideoAssets.VERSION + " " + ckptSha + (cameraId == null || cameraId.isEmpty() ? "" : " camera=" + cameraId);
    }

    /** The camera motion LoRA file (downloaded on first use, 77 MB), or null for none. */
    private File cameraLora(String cameraId, Status status) throws IOException {
        String[] c = NpuVideoAssets.camera(cameraId);
        if (c[2] == null) return null;
        File f = new File(root(), "motion-lora/" + c[0] + ".safetensors");
        if (!f.getParentFile().isDirectory() && !f.getParentFile().mkdirs()) throw new IOException("作成できません: " + f.getParentFile());
        fetch("https://huggingface.co/guoyww/animatediff-motion-lora-" + c[0] + "/resolve/" + c[2]
                + "/diffusion_pytorch_model.safetensors", f, Long.parseLong(c[3]), c[4], status);
        return f;
    }

    /** Same, with a camera motion LoRA merged into the motion module ("" = none). */
    public void ensureVideoBuilt(String modelId, File checkpoint, String ckptSha, String cameraId, Status status)
            throws IOException {
        File out = videoDir(modelId, cameraId);
        File stamp = new File(out, ".built");
        String want = videoStamp(ckptSha, cameraId);
        try {
            if (stamp.isFile() && IoUtil.readString(stamp).equals(want)) return;
        } catch (IOException ignore) {
        }
        deleteTree(out);                      // an older split may have had more parts
        deleteTree(videoCacheDir(modelId, cameraId));
        out.mkdirs();
        File assets = videoAssetDir();
        String[] parts = NpuVideoPipeline.partsIn(assets, ".map.json");
        if (parts.length == 0) throw new IOException("動画用テンプレートがありません");
        File lora = cameraLora(cameraId, status);
        for (int i = 0; i < parts.length; i++) {
            String label = "動画 UNet " + (i + 1) + "/" + parts.length;
            NpuModelAssembler.assemble(assets, parts[i], checkpoint, motionFile(), lora, out,
                    p -> status.onStatus("NPU 用に変換中（" + label + "） " + p + "%"));
        }
        IoUtil.copy(new File(assets, "taesd_decoder_video.onnx"), new File(out, "taesd_decoder_video.onnx"));
        IoUtil.writeString(stamp, want);
    }

    /** Size of a built video UNet part's weights in MB (0 if not built). */
    public int videoPartMb(String modelId, String cameraId, String part) {
        return (int) (new File(videoDir(modelId, cameraId), part + ".weights").length() / 1_000_000);
    }

    /** Opens the video pipeline (compiles + caches the 3 video UNet parts on first use). */
    public NpuVideoPipeline openVideo(String modelId, String cameraId, NpuPipeline.Log log, java.util.Set<String> failed)
            throws IOException {
        Map<String, String> qnn = htpOptions(log);
        // the EPContext node records the HTP spill-fill size, so the 27 contexts can share ONE buffer
        qnn.put("enable_htp_spill_fill_buffer", NpuVideoPipeline.SPILL_FILL);
        return new NpuVideoPipeline(modelDir(modelId), videoDir(modelId, cameraId), qnn, videoCacheDir(modelId, cameraId),
                log, failed);
    }

    /** "d0.mm0（5 MB）" for a video part, from the release's video_parts.json (null if unknown). */
    public String videoPartInfo(String part) {
        try {
            org.json.JSONArray a = new org.json.JSONObject(IoUtil.readString(new File(videoAssetDir(), "video_parts.json")))
                    .getJSONArray("parts");
            for (int i = 0; i < a.length(); i++) {
                org.json.JSONObject o = a.getJSONObject(i);
                if (part.equals(o.getString("name"))) return o.getString("layers") + "（" + o.getInt("mb") + " MB）";
            }
        } catch (Exception ignore) {
        }
        return null;
    }

    /** Removes only the compiled HTP contexts of the IMAGE model {@code modelId} (video kept). */
    public void deleteCompiled(String modelId) {
        deleteTree(cacheDir(modelId));
    }

    /** Removes the built model and compiled cache for {@code modelId} (e.g. when the model is deleted). */
    public void delete(String modelId) {
        deleteTree(modelDir(modelId));
        deleteTree(cacheDir(modelId));
        deleteTree(videoCacheRoot(modelId));
    }

    private static void deleteTree(File f) {
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) deleteTree(k);
        f.delete();
    }

    private static void download(String url, File dst) throws IOException {
        download(url, dst, 0, null, null);
    }

    private static void download(String url, File dst, long size, Status status, String label) throws IOException {
        for (int redirects = 0; redirects < 6; redirects++) {
            HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
            c.setConnectTimeout(20000);
            c.setReadTimeout(60000);
            c.setInstanceFollowRedirects(false);   // GitHub -> objects.githubusercontent.com (https)
            int code = c.getResponseCode();
            if (code >= 300 && code < 400) {
                String loc = c.getHeaderField("Location");
                c.disconnect();
                if (loc == null) throw new IOException("リダイレクト先がありません: " + url);
                url = new URL(new URL(url), loc).toString();
                continue;
            }
            if (code != 200) {
                c.disconnect();
                throw new IOException("ダウンロード失敗 (HTTP " + code + "): " + url);
            }
            try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(dst)) {
                byte[] buf = new byte[65536];
                int n;
                long got = 0;
                int lastPct = -1;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                    got += n;
                    if (status != null && size > 0) {
                        int pct = (int) (got * 100 / size);
                        if (pct != lastPct) {
                            lastPct = pct;
                            status.onStatus("ダウンロード中… " + label + " " + pct + "%");
                        }
                    }
                }
            } finally {
                c.disconnect();
            }
            return;
        }
        throw new IOException("リダイレクトが多すぎます: " + url);
    }

    static String sha256(File f) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
            StringBuilder sb = new StringBuilder();
            for (byte b : md.digest()) sb.append(String.format(Locale.US, "%02x", b));
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IOException(e);
        }
    }
}
