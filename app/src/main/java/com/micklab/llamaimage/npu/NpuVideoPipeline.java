package com.micklab.llamaimage.npu;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Text-to-video with AnimateDiff-Lightning (ByteDance, CreativeML OpenRAIL-M) on an SD1.5
 * checkpoint: the video UNet ({@link #parts}, scripts/npu-video) runs on the NPU, the text encoder
 * and the TAESD decoder (small, run once / per frame) on the ORT CPU provider.
 *
 * Static shapes come from the graph: sample [F, 4, h, w] (the frames are the batch), timestep [1],
 * encoder_hidden_states [1, 77, 768]. Sampler = diffusers' EulerDiscreteScheduler as Lightning
 * prescribes: linear betas 0.00085..0.012, "trailing" timesteps, epsilon prediction, CFG 1 (one
 * UNet pass per step, no negative prompt).
 */
public final class NpuVideoPipeline implements Closeable {
        /** vunet_0 .. vunet_{n-1} present in {@code dir} as {@code <name><suffix>} (count set by the export). */
    public static String[] partsIn(File dir, String suffix) {
        int n = 0;
        while (new File(dir, "vunet_" + n + suffix).isFile()) n++;
        String[] p = new String[n];
        for (int i = 0; i < n; i++) p[i] = "vunet_" + i;
        return p;
    }

    private final String[] parts;
    private final File videoDir, baseDir;
    private static final int TRAIN_STEPS = 1000;

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession[] unet;
    /** Parts opened per use (open, run, close) because the device could not hold every context at once. */
    private boolean onDemand;
    /** Input names per part. */
    private String[][] inputs;
    private final Map<String, String> qnn;
    private final File cacheDir;
    private final NpuPipeline.Log log;
    private final OrtSession textEncoder, decoder;
    private final ClipTokenizer tokenizer;
    public final int frames, latent, size;
    private final double[] sigmaTable = new double[TRAIN_STEPS];

    /**
     * @param baseDir  the image NPU model dir (text_encoder.onnx + tokenizer files)
     * @param videoDir vunet_*.onnx (+ .weights) and taesd_decoder_video.onnx
     */
    /** Set false for a first attempt: a cached context that does not load then throws (see NpuPipeline.open). */
    public static volatile boolean recompileOnLoadFailure = true;

    public NpuVideoPipeline(File baseDir, File videoDir, Map<String, String> qnnOptions, File cacheDir,
                            NpuPipeline.Log log) throws IOException {
        this(baseDir, videoDir, qnnOptions, cacheDir, log, new java.util.HashSet<>());
    }

    /**
     * @param failed parts that failed before (compiled LAST; parts that compile are removed, parts
     *               whose compile throws are added). Every other part is still compiled and cached
     *               first; if any part still fails, this throws, naming them.
     */
    public NpuVideoPipeline(File baseDir, File videoDir, Map<String, String> qnnOptions, File cacheDir,
                            NpuPipeline.Log log, java.util.Set<String> failed) throws IOException {
        this.videoDir = videoDir;
        this.baseDir = baseDir;
        // Loading WITHOUT enable_htp_spill_fill_buffer: with it the HTP refused the 3rd-6th resident
        // context (1007); without it 17 loaded (v11). Compiling keeps it (cache marker logic).
        if (qnnOptions != null) {
            this.qnn = new HashMap<>(qnnOptions);
            this.qnn.remove("enable_htp_spill_fill_buffer");
        } else {
            this.qnn = null;
        }
        this.cacheDir = cacheDir;
        this.log = log;
        parts = partsIn(videoDir, ".onnx");
        if (parts.length == 0) throw new IOException("動画 UNet がありません: " + videoDir);
        unet = new OrtSession[parts.length];
        tokenizer = new ClipTokenizer(new File(baseDir, "tokenizer_vocab.json"), new File(baseDir, "tokenizer_merges.txt"));
        OrtSession te = null, dec = null;
        try {
            if (qnnOptions != null && cacheDir != null) {
                // pass 1: compile + cache, one at a time. Parts that failed before go LAST (every
                // part is needed, so skipping them only postpones the error; the others get cached
                // first in case the retry ends the process again).
                java.util.List<Integer> order = new java.util.ArrayList<>();
                for (int i = 0; i < parts.length; i++) if (!failed.contains(parts[i])) order.add(i);
                for (int i = 0; i < parts.length; i++) if (failed.contains(parts[i])) order.add(i);
                java.util.Set<String> before = new java.util.HashSet<>(failed);
                boolean sf = SPILL_FILL.equals(qnnOptions.get("enable_htp_spill_fill_buffer"));
                for (int i : order) {
                    if (NpuPipeline.contextFile(cacheDir, parts[i]).isFile() && sf && !sfMarker(cacheDir, parts[i]).isFile()) {
                        NpuPipeline.deleteContext(cacheDir, parts[i]);   // compiled without the spill-fill size
                    }
                    if (NpuPipeline.contextFile(cacheDir, parts[i]).isFile()) { failed.remove(parts[i]); continue; }
                    if (before.contains(parts[i])) log.log("NPU " + parts[i] + ": 前回失敗したパートをもう一度最適化します");
                    log.stage(i + 1, parts.length, parts[i]);
                    try {
                        unet[i] = NpuPipeline.compile(new File(videoDir, parts[i] + ".onnx"), qnnOptions, cacheDir, log,
                                compileConfig(parts[i]));
                        failed.remove(parts[i]);
                        if (sf) IoUtil.writeString(sfMarker(cacheDir, parts[i]), "1");
                    } catch (OrtException e) {
                        failed.add(parts[i]);
                        log.log("NPU " + parts[i] + ": 最適化に失敗 — " + e.getMessage());
                    }
                }
                log.stage(0, parts.length, null);                  // compiling finished
                if (!failed.isEmpty()) {
                    java.util.List<String> f = new java.util.ArrayList<>(failed);
                    java.util.Collections.sort(f, (a, b) -> Integer.compare(index(a), index(b)));
                    throw new IllegalStateException("NPU で最適化できないパート " + f.size() + " 個: " + f);
                }
            }
            if (qnnOptions == null) {
                inputs = new String[parts.length][];
                for (int i = 0; i < parts.length; i++) {                // JVM test
                    unet[i] = cpuSession(new File(videoDir, parts[i] + ".onnx"));
                    inputs[i] = unet[i].getInputNames().toArray(new String[0]);
                }
            } else {
                openAllShared();                                  // pass 2: open from the cache
            }
            te = cpuSession(new File(baseDir, "text_encoder.onnx"));
            dec = cpuSession(new File(videoDir, "taesd_decoder_video.onnx"));
            OrtSession s0 = session(0);
            try {
                long[] shape = ((ai.onnxruntime.TensorInfo) s0.getInputInfo().get("sample").getInfo()).getShape();
                frames = (int) shape[0];
                latent = (int) shape[2];
            } finally {
                release(0, s0);
            }
        } catch (OrtException | IOException | RuntimeException e) {
            for (OrtSession x : unet) NpuPipeline.closeQuietly(x);
            NpuPipeline.closeQuietly(te);
            NpuPipeline.closeQuietly(dec);
            throw new IOException("NPU（動画）セッションを作成できません: " + e.getMessage(), e);
        }
        textEncoder = te;
        decoder = dec;
        size = latent * 8;
        // linear betas (torch.linspace in float32, like diffusers), sigma_t = sqrt((1 - acp) / acp)
        double acp = 1.0;
        for (int t = 0; t < TRAIN_STEPS; t++) {
            float beta = 0.00085f + (0.012f - 0.00085f) * t / (TRAIN_STEPS - 1);
            acp *= 1.0 - beta;
            sigmaTable[t] = Math.sqrt((1.0 - acp) / acp);
        }
    }

    static final String SPILL_FILL = "1";

    /** Context model node names prefixed per part (contexts shared across sessions must not collide). */
    private static Map<String, String> compileConfig(String part) {
        Map<String, String> c = new HashMap<>();
        c.put("ep.context_node_name_prefix", part + "_");
        return c;
    }

    private static File sfMarker(File cacheDir, String part) {
        return new File(cacheDir, part + "_ctx.sf");
    }

    /**
     * Opens the cached parts that fit in memory; the rest are opened per use (onDemand). On the
     * device a context costs far more than its binary: the 64x64 all-frames parts (tiny binaries)
     * ~1.2 GB each, the low-resolution parts (large binaries) 0.3-0.7 GB, so all 27 do not fit
     * (v11: 1002 at the 17th; sharing the spill-fill buffer did not help). The parts with the
     * largest binaries (slowest to load, cheapest to keep) stay resident.
     */
    private void openAllShared() throws OrtException {
        if (cacheDir == null) {
            for (int i = 0; i < parts.length; i++) {
                if (unet[i] == null) unet[i] = NpuPipeline.open(new File(videoDir, parts[i] + ".onnx"), qnn, null, log);
            }
            inputs = new String[parts.length][];
            for (int i = 0; i < parts.length; i++) inputs[i] = unet[i].getInputNames().toArray(new String[0]);
            return;
        }
        Integer[] order = new Integer[parts.length];
        long[] bin = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            order[i] = i;
            bin[i] = binBytes(parts[i]);
        }
        java.util.Arrays.sort(order, (a, b) -> Long.compare(bin[b], bin[a]));
        long avail = memAvailable(), budget = avail - (4500L << 20), used = 0;
        int resident = 0;
        for (; resident < order.length; resident++) {
            long cost = bin[order[resident]] * 5 / 2 + (300L << 20);
            if (avail <= 0 || used + cost > budget || resident >= MAX_RESIDENT) break;
            used += cost;
        }
        log.log("NPU 動画: 空き " + (avail >> 20) + " MB → 常駐 " + resident + "/" + parts.length + " パート（見込み "
                + (used >> 20) + " MB）、残りは使うたびに読込");
        int k = 0;
        try {
            for (; k < resident; k++) {
                int i = order[k];
                if (unet[i] == null) {
                    unet[i] = NpuPipeline.open(new File(videoDir, parts[i] + ".onnx"), qnn, cacheDir, log, false);
                    residents.add(i);
                }
            }
        } catch (OrtException e) {
            log.log("NPU 動画: 常駐 " + (k + 1) + " パート目で読込に失敗（" + e.getMessage() + "）→ 1 つ閉じて余裕を残します");
            evictOne();
        }
        onDemand = residents.size() < parts.length;
        inputs = new String[parts.length][];   // input names of every part (to free values no later part needs)
        for (int i = 0; i < parts.length; i++) {
            OrtSession si = session(i);
            try {
                inputs[i] = si.getInputNames().toArray(new String[0]);
            } finally {
                release(i, si);
            }
        }
    }

    private long binBytes(String part) {
        long n = 0;
        File[] fs = cacheDir.listFiles();
        if (fs != null) for (File f : fs) if (f.getName().startsWith(part + "_ctx") && f.getName().endsWith(".bin")) n += f.length();
        return n;
    }

    /** MemAvailable from /proc/meminfo in bytes (-1 if unreadable). */
    private static long memAvailable() {
        try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.FileReader("/proc/meminfo"))) {
            for (String l; (l = r.readLine()) != null; ) {
                if (l.startsWith("MemAvailable:")) return Long.parseLong(l.replaceAll("[^0-9]", "")) << 10;
            }
        } catch (IOException | RuntimeException ignore) {
        }
        return -1;
    }

    /** Part {@code p}'s session: the resident one, or (onDemand) freshly opened; give it back with release. */
    /**
     * Parts kept open between uses. 0: on the device, 7-10 resident contexts plus parts opened per
     * use made the HTP refuse contexts (1007) or crash while running (SSR), whatever the free RAM;
     * every part opened per use (~10 s of loading per UNet pass) is the configuration that worked.
     */
    static int MAX_RESIDENT = 0;

    /** Resident parts in load order (the last ones are closed first when a per-use part does not load). */
    private final List<Integer> residents = new ArrayList<>();

    private boolean evictOne() {
        if (residents.isEmpty()) return false;
        int i = residents.remove(residents.size() - 1);
        NpuPipeline.closeQuietly(unet[i]);
        unet[i] = null;
        onDemand = true;
        return true;
    }

    private OrtSession session(int p) throws OrtException {
        if (unet[p] != null) return unet[p];
        for (;;) {
            try {
                return NpuPipeline.open(new File(videoDir, parts[p] + ".onnx"), qnn, cacheDir, log, false);
            } catch (OrtException e) {
                if (!evictOne()) throw e;   // the HTP is full (1002/1007): close a resident part and retry
                log.log("NPU 動画: " + parts[p] + " を読み込めないため常駐パートを 1 つ閉じました（常駐 " + residents.size()
                        + "）: " + e.getMessage());
            }
        }
    }

    private void release(int p, OrtSession s) {
        if (s != unet[p]) NpuPipeline.closeQuietly(s);
    }

    /**
     * Prefetch: part p+1 is opened on a background thread while part p runs, so the ~8 s of context
     * loading per UNet pass overlaps the HTP compute (at most two contexts are loaded at once).
     * Turned off for the process after an NPU failure with it on (see MainActivity's retry).
     */
    public static volatile boolean prefetch = true;
    private final java.util.concurrent.ExecutorService loader = java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "npu-video-prefetch");
        t.setDaemon(true);
        return t;
    });
    private java.util.concurrent.Future<OrtSession> pending;
    private int pendingPart = -1, prefetchFailures;
    /** Per pass: time waiting for a part to load / running / closing (ms). */
    private long waitMs, runMs, closeMs;

    private void startPrefetch(int p) {
        if (!prefetch || prefetchFailures >= 2 || pending != null || unet[p] != null || qnn == null) return;
        final File model = new File(videoDir, parts[p] + ".onnx");
        pendingPart = p;
        pending = loader.submit(() -> NpuPipeline.open(model, qnn, cacheDir, log, false));
    }

    /** Part p: the prefetched session if it is p, else opened now. */
    private OrtSession take(int p) throws OrtException {
        if (pending != null) {
            java.util.concurrent.Future<OrtSession> f = pending;
            int q = pendingPart;
            pending = null;
            pendingPart = -1;
            OrtSession s = null;
            try {
                s = f.get();
            } catch (java.util.concurrent.ExecutionException e) {
                prefetchFailures++;
                log.log("NPU 動画: " + parts[q] + " の先読みに失敗（読み込み直します）: " + e.getCause());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("中断されました", e);
            }
            if (q == p && s != null) return s;
            NpuPipeline.closeQuietly(s);
        }
        return session(p);
    }

    /** Closes a prefetched part nobody will use (end of a window, before diagnose, close). */
    public void dropPrefetch() {
        if (pending == null) return;
        java.util.concurrent.Future<OrtSession> f = pending;
        pending = null;
        pendingPart = -1;
        try {
            NpuPipeline.closeQuietly(f.get());
        } catch (Exception ignore) {
        }
    }

    /** The video asset set this build expects (failed-part records are kept per set). */
    public static String assetsVersion() {
        return NpuVideoAssets.VERSION;
    }

    private static int index(String part) {
        try {
            return Integer.parseInt(part.substring(part.lastIndexOf('_') + 1));
        } catch (RuntimeException e) {
            return Integer.MAX_VALUE;
        }
    }

    private OrtSession cpuSession(File model) throws OrtException {
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        // The fp16 graphs: ORT-CPU has no float16 kernel for the fused com.microsoft.Gelu etc.
        so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        so.setCPUArenaAllocator(false);   // several CPU sessions (JVM test: every UNet part)
        return env.createSession(model.getAbsolutePath(), so);
    }

    /** Lightning "trailing" timesteps: round(arange(1000, 0, -1000/steps)) - 1, e.g. 999 749 499 249. */
    public static int[] timesteps(int steps) {
        int[] ts = new int[steps];
        for (int i = 0; i < steps; i++) ts[i] = (int) Math.round(TRAIN_STEPS - i * (double) TRAIN_STEPS / steps) - 1;
        return ts;
    }

    public interface Listener {
        void onStep(int step, int steps, long ms);

        boolean isCancelled();
    }

    /** Returns {@link #frames} RGB frames (size*size*3), or null if cancelled. */
    public List<byte[]> generate(String prompt, int steps, long seed, Listener listener) throws OrtException {
        float[] x = generateLatents(prompt, steps, seed, null, 0, listener);
        if (x == null) return null;
        List<byte[]> out = new ArrayList<>();
        for (int f = 0; f < frames; f++) {
            if (listener.isCancelled()) return null;
            out.add(decodeFrame(x, f));
        }
        return out;
    }

    private String hiddenPrompt;
    private float[] hiddenCache;

    private float[] hidden(String prompt) throws OrtException {
        if (prompt.equals(hiddenPrompt)) return hiddenCache;
        int[] ids = tokenizer.encode(prompt);
        try (OnnxTensor in = OnnxTensor.createTensor(env, IntBuffer.wrap(ids), new long[]{1, ClipTokenizer.LENGTH});
             OrtSession.Result r = NpuPipeline.run(textEncoder, "text_encoder", NpuPipeline.single("input_ids", in))) {
            hiddenCache = NpuPipeline.floats(r);
            hiddenPrompt = prompt;
            return hiddenCache;
        }
    }

    /**
     * Samples one window of {@link #frames} latents (frames*4*latent*latent), or null if cancelled.
     * @param anchor    null: text-to-video. Otherwise the clean latent (4*latent*latent) of frame 0:
     *                  every frame starts from it (img2img from step {@code startStep}) and frame 0
     *                  is put back on it, noised to the current sigma, before every step — the
     *                  motion module then moves the other frames away from it coherently. Used for
     *                  "animate this image" and for chaining windows (anchor = last frame before).
     * @param startStep first step run with an anchor (0 = from pure noise, larger = closer to the anchor).
     */
    public float[] generateLatents(String prompt, int steps, long seed, float[] anchor, int startStep, Listener listener)
            throws OrtException {
        return generateLatents(prompt, null, 1f, steps, seed, anchor, startStep, listener);
    }

    /** @param cfg &gt; 1: classifier-free guidance against {@code negative} (two UNet passes per step). */
    public float[] generateLatents(String prompt, String negative, float cfg, int steps, long seed, float[] anchor,
                                   int startStep, Listener listener) throws OrtException {
        float[] hidden = hidden(prompt);
        float[] hiddenNeg = cfg > 1f ? hidden(negative == null ? "" : negative).clone() : null;
        if (hiddenNeg != null) hidden = hidden(prompt);
        int[] ts = timesteps(steps);
        double[] sig = new double[steps + 1];
        for (int i = 0; i < steps; i++) sig[i] = sigmaTable[ts[i]];
        sig[steps] = 0;
        int per = 4 * latent * latent, n = frames * per;
        int s0 = anchor == null ? 0 : Math.max(0, Math.min(steps - 1, startStep));
        float[] x = new float[n];
        Random rng = new Random(seed);
        for (int i = 0; i < n; i++) x[i] = (float) (rng.nextGaussian() * sig[s0]);   // init_noise_sigma = max sigma (trailing)
        float[] noise0 = null;
        int k = 0;   // anchored frames: 1 (first frame) or more (the previous window's last frames)
        if (anchor != null) {
            if (anchor.length % per != 0 || anchor.length / per >= frames)
                throw new IllegalArgumentException("anchor latent " + anchor.length + " != k * " + per);
            k = anchor.length / per;
            int last = (k - 1) * per;   // free frames start from the newest anchored frame
            for (int f = 0; f < frames; f++)
                for (int i = 0; i < per; i++) x[f * per + i] += anchor[(f < k ? f * per : last) + i];
            noise0 = new float[anchor.length];
            for (int i = 0; i < noise0.length; i++) noise0[i] = (float) rng.nextGaussian();
        }
        float[] in = new float[n];
        try {
        for (int s = s0; s < steps; s++) {
            if (listener.isCancelled()) return null;
            long t0 = System.currentTimeMillis();
            if (anchor != null) for (int i = 0; i < k * per; i++) x[i] = anchor[i] + (float) sig[s] * noise0[i];
            if (anchor != null && motionMask != null) keepStatic(x, anchor, noise0, (float) sig[s]);
            float scale = (float) (1.0 / Math.sqrt(sig[s] * sig[s] + 1.0));
            for (int i = 0; i < n; i++) in[i] = x[i] * scale;
            float[] eps = unet(in, ts[s], hidden);
            if (hiddenNeg != null) {
                float[] un = unet(in, ts[s], hiddenNeg);
                for (int i = 0; i < n; i++) eps[i] = un[i] + cfg * (eps[i] - un[i]);
            }
            float dt = (float) (sig[s + 1] - sig[s]);
            for (int i = 0; i < n; i++) x[i] += eps[i] * dt;     // Euler, epsilon: d = eps
            listener.onStep(s - s0 + 1, steps - s0, System.currentTimeMillis() - t0);
        }
        } finally {
            dropPrefetch();   // part 0 of a step that will not come (the next window prefetches again)
        }
        if (anchor != null) System.arraycopy(anchor, 0, x, 0, k * per);
        if (anchor != null && motionMask != null) keepStatic(x, anchor, noise0, 0f);
        return x;
    }

    /** latent x latent, 1 = may move, 0 = kept as the anchor (null = everything moves). */
    private float[] motionMask;

    /** Limits motion to a region (like img2img's change range); needs an anchor (first frame). */
    public void setMotionMask(float[] mask) {
        if (mask != null && mask.length != latent * latent)
            throw new IllegalArgumentException("mask " + mask.length + " != " + latent * latent);
        motionMask = mask;
    }

    /** Outside the mask every frame is reset to the anchor (at noise level sig, same noise for all frames). */
    private void keepStatic(float[] x, float[] anchor, float[] noise0, float sig) {
        int ll = latent * latent, per = 4 * ll;
        for (int f = 0; f < frames; f++) {
            for (int c = 0; c < 4; c++) {
                for (int i = 0; i < ll; i++) {
                    float m = motionMask[i];
                    if (m >= 1f) continue;
                    int k = c * ll + i, j = f * per + k;
                    x[j] = m * x[j] + (1f - m) * (anchor[k] + sig * noise0[k]);
                }
            }
        }
    }

    /** UNet passes a window takes from {@code startStep} (with an anchor) — for time estimates. */
    public static int passes(int steps, boolean anchored, int startStep) {
        return anchored ? steps - Math.max(0, Math.min(steps - 1, startStep)) : steps;
    }

    /** Frame {@code f}'s latent out of a window. */
    /** Frames {@code from}..{@code from+n-1}'s latents, concatenated (anchor for the next window). */
    public float[] frameLatents(float[] x, int from, int n) {
        int per = 4 * latent * latent;
        float[] out = new float[n * per];
        System.arraycopy(x, from * per, out, 0, n * per);
        return out;
    }

    public float[] frameLatent(float[] x, int f) {
        int per = 4 * latent * latent;
        float[] one = new float[per];
        System.arraycopy(x, f * per, one, 0, per);
        return one;
    }

    public byte[] decodeFrame(float[] x, int f) throws OrtException {
        return decode(frameLatent(x, f));
    }

    private OrtSession encoder;

    /** RGB (size*size*3) -> latent (4*latent*latent) with the image model's TAESD encoder (CPU). */
    public float[] encode(byte[] rgb) throws OrtException {
        if (encoder == null) encoder = cpuSession(new File(baseDir, "taesd_encoder.onnx"));
        int n = size * size;
        float[] chw = new float[3 * n];
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < 3; c++) chw[c * n + i] = (rgb[i * 3 + c] & 0xFF) / 255f;
        }
        try (OnnxTensor in = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), new long[]{1, 3, size, size});
             OrtSession.Result r = NpuPipeline.run(encoder, "taesd_encoder", NpuPipeline.single("image", in))) {
            return NpuPipeline.floats(r);
        }
    }

    private float[] unet(float[] sample, float t, float[] hidden) throws OrtException {
        Map<String, OnnxTensor> vals = new HashMap<>();
        List<AutoCloseable> results = new ArrayList<>();
        try {
            vals.put("sample", OnnxTensor.createTensor(env, FloatBuffer.wrap(sample), new long[]{frames, 4, latent, latent}));
            vals.put("timestep", OnnxTensor.createTensor(env, FloatBuffer.wrap(new float[]{t}), new long[]{1}));
            vals.put("encoder_hidden_states", OnnxTensor.createTensor(env, FloatBuffer.wrap(hidden),
                    new long[]{1, ClipTokenizer.LENGTH, NpuPipeline.HIDDEN}));
            waitMs = runMs = closeMs = 0;
            for (int p = 0; p < unet.length; p++) {
                long a = System.currentTimeMillis();
                OrtSession s = take(p);
                long b = System.currentTimeMillis();
                startPrefetch((p + 1) % unet.length);   // the next part (after the last: part 0 of the next step)
                try {
                    Map<String, OnnxTensor> in = new HashMap<>();
                    for (String name : s.getInputNames()) {
                        OnnxTensor v = vals.get(name);
                        if (v == null) throw new IllegalStateException(parts[p] + ": 入力 " + name + " がありません");
                        in.put(name, v);
                    }
                    vals.putAll(runPart(s, parts[p], in, results, false));
                } finally {
                    long c = System.currentTimeMillis();
                    release(p, s);
                    waitMs += b - a;
                    runMs += c - b;
                    closeMs += System.currentTimeMillis() - c;
                }
                freeDead(p, vals, results);
            }
            log.log("NPU 動画: UNet 1 回 読込待ち " + waitMs + "ms / 実行 " + runMs + "ms / 解放 " + closeMs + "ms"
                    + (prefetch && prefetchFailures < 2 ? "（先読みあり）" : "（先読みなし）"));
            OnnxTensor out = vals.get("noise_pred");
            if (out == null) throw new IllegalStateException("noise_pred がありません");
            FloatBuffer fb = out.getFloatBuffer();
            float[] eps = new float[fb.remaining()];
            fb.get(eps);
            return eps;
        } finally {
            for (AutoCloseable r : results) closeQuietly(r);
            for (String name : new String[]{"sample", "timestep", "encoder_hidden_states"}) {
                OnnxTensor v = vals.get(name);
                if (v != null) v.close();
            }
        }
    }

    /** Frees the values (owned by {@code results}) that no part after {@code p} reads. */
    private void freeDead(int p, Map<String, OnnxTensor> vals, List<AutoCloseable> results) {
        java.util.Set<String> later = new java.util.HashSet<>();
        later.add("noise_pred");
        for (int q = p + 1; q < parts.length; q++) java.util.Collections.addAll(later, inputs[q]);
        for (java.util.Iterator<Map.Entry<String, OnnxTensor>> it = vals.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<String, OnnxTensor> e = it.next();
            if (later.contains(e.getKey()) || !results.remove(e.getValue())) continue;
            e.getValue().close();
            it.remove();
        }
    }

    private static void closeQuietly(AutoCloseable c) {
        try {
            c.close();
        } catch (Exception ignore) {
        }
    }

    /**
     * True for a part exported for ONE frame (the 64x64 spatial transformers: compiling them for
     * all frames at once crashed the HTP compiler on the device); it is run once per frame.
     */
    private boolean perFrame(OrtSession s) throws OrtException {
        if (frames <= 1) return false;
        for (Map.Entry<String, ai.onnxruntime.NodeInfo> e : s.getInputInfo().entrySet()) {
            if (e.getKey().equals("encoder_hidden_states")) continue;
            long[] sh = ((ai.onnxruntime.TensorInfo) e.getValue().getInfo()).getShape();
            return sh.length == 4 && sh[0] == 1;
        }
        return false;
    }

    /**
     * Runs a part; everything it returns is added to {@code owned} (closed by the caller).
     * @param copy outputs are copied out of the session's memory (the session is closed after this).
     */
    private Map<String, OnnxTensor> runPart(OrtSession session, String name, Map<String, OnnxTensor> in,
                                            List<AutoCloseable> owned, boolean copy) throws OrtException {
        Map<String, OnnxTensor> out = new HashMap<>();
        if (!perFrame(session)) {
            OrtSession.Result r = NpuPipeline.run(session, name, in);
            if (!copy) {   // each output owned on its own (freed when no later part needs it); outputs keep
                           // their allocator alive, so they stay valid after an onDemand session is closed
                for (Map.Entry<String, ai.onnxruntime.OnnxValue> e : r) {
                    owned.add(e.getValue());
                    out.put(e.getKey(), (OnnxTensor) e.getValue());
                }
                return out;
            }
            try {
                for (Map.Entry<String, ai.onnxruntime.OnnxValue> e : r) {
                    OnnxTensor v = (OnnxTensor) e.getValue();
                    OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf(v.getFloatBuffer())), v.getInfo().getShape());
                    owned.add(t);
                    out.put(e.getKey(), t);
                }
            } finally {
                r.close();
            }
            return out;
        }
        Map<String, float[]> whole = new HashMap<>();
        Map<String, long[]> shapes = new HashMap<>();
        Map<String, FloatBuffer> src = new HashMap<>();   // getFloatBuffer() copies: once per input
        for (Map.Entry<String, OnnxTensor> e : in.entrySet()) {
            if (!e.getKey().equals("encoder_hidden_states") && e.getValue().getInfo().getShape()[0] == frames)
                src.put(e.getKey(), e.getValue().getFloatBuffer());
        }
        for (int f = 0; f < frames; f++) {
            Map<String, OnnxTensor> one = new HashMap<>();
            List<OnnxTensor> made = new ArrayList<>();
            try {
                for (Map.Entry<String, OnnxTensor> e : in.entrySet()) {
                    OnnxTensor v = e.getValue();
                    FloatBuffer fb = src.get(e.getKey());
                    if (fb == null) { one.put(e.getKey(), v); continue; }
                    long[] sh = v.getInfo().getShape();
                    int per = fb.capacity() / frames;
                    float[] a = new float[per];
                    fb.position(f * per);
                    fb.get(a);
                    long[] s1 = sh.clone();
                    s1[0] = 1;
                    OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), s1);
                    made.add(t);
                    one.put(e.getKey(), t);
                }
                try (OrtSession.Result r = NpuPipeline.run(session, name, one)) {
                    for (Map.Entry<String, ai.onnxruntime.OnnxValue> e : r) {
                        OnnxTensor t = (OnnxTensor) e.getValue();
                        FloatBuffer fb = t.getFloatBuffer();
                        int per = fb.remaining();
                        float[] w = whole.get(e.getKey());
                        if (w == null) {
                            w = new float[per * frames];
                            whole.put(e.getKey(), w);
                            long[] sh = t.getInfo().getShape().clone();
                            sh[0] = frames;
                            shapes.put(e.getKey(), sh);
                        }
                        fb.get(w, f * per, per);
                    }
                }
            } finally {
                for (OnnxTensor t : made) t.close();
            }
        }
        for (Map.Entry<String, float[]> e : whole.entrySet()) {
            OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(e.getValue()), shapes.get(e.getKey()));
            owned.add(t);
            out.put(e.getKey(), t);
        }
        return out;
    }

    /**
     * Accuracy check of the NPU against the ORT CPU provider, part by part: one UNet pass (first
     * step of {@code prompt}/{@code seed}); every part runs on the NPU and on the CPU with the SAME
     * inputs (the NPU chain's), outputs compared (cosine, max |diff|, max |cpu|). Slow (CPU).
     */
    public void diagnose(String prompt, long seed, NpuPipeline.Log log) throws OrtException {
        float[] hidden;
        int[] ids = tokenizer.encode(prompt);
        try (OnnxTensor in = OnnxTensor.createTensor(env, IntBuffer.wrap(ids), new long[]{1, ClipTokenizer.LENGTH});
             OrtSession.Result r = NpuPipeline.run(textEncoder, "text_encoder", NpuPipeline.single("input_ids", in))) {
            hidden = NpuPipeline.floats(r);
        }
        dropPrefetch();
        int t = timesteps(4)[0];
        double s0 = sigmaTable[t];
        int n = frames * 4 * latent * latent;
        float[] x = new float[n];
        Random rng = new Random(seed);
        float scale = (float) (1.0 / Math.sqrt(s0 * s0 + 1.0));
        for (int i = 0; i < n; i++) x[i] = (float) (rng.nextGaussian() * s0) * scale;
        Map<String, OnnxTensor> vals = new HashMap<>();
        List<AutoCloseable> results = new ArrayList<>();
        try {
            vals.put("sample", OnnxTensor.createTensor(env, FloatBuffer.wrap(x), new long[]{frames, 4, latent, latent}));
            vals.put("timestep", OnnxTensor.createTensor(env, FloatBuffer.wrap(new float[]{t}), new long[]{1}));
            vals.put("encoder_hidden_states", OnnxTensor.createTensor(env, FloatBuffer.wrap(hidden),
                    new long[]{1, ClipTokenizer.LENGTH, NpuPipeline.HIDDEN}));
            for (int p = 0; p < unet.length; p++) {
                Map<String, OnnxTensor> in = new HashMap<>();
                OrtSession sp = session(p);
                long t0, tn;
                Map<String, OnnxTensor> rn;
                try {
                    for (String name : sp.getInputNames()) in.put(name, vals.get(name));
                    t0 = System.currentTimeMillis();
                    rn = runPart(sp, parts[p], in, results, false);
                    tn = System.currentTimeMillis() - t0;
                } finally {
                    release(p, sp);
                }
                StringBuilder sb = new StringBuilder("診断 " + parts[p] + "（NPU " + tn + "ms）:");
                List<AutoCloseable> cpuOwned = new ArrayList<>();
                try (OrtSession cpu = cpuSession(new File(videoDir, parts[p] + ".onnx"))) {
                    Map<String, OnnxTensor> rc = runPart(cpu, parts[p] + "(CPU)", in, cpuOwned, false);
                    for (Map.Entry<String, OnnxTensor> e : rn.entrySet()) {
                        float[] a = buf(e.getValue().getFloatBuffer());
                        float[] b = buf(rc.get(e.getKey()).getFloatBuffer());
                        double dot = 0, na = 0, nb = 0, md = 0, mb = 0, mn = 0;
                        int bad = 0;
                        for (int i = 0; i < a.length; i++) {
                            if (!Float.isFinite(a[i])) { bad++; continue; }
                            dot += (double) a[i] * b[i];
                            na += (double) a[i] * a[i];
                            nb += (double) b[i] * b[i];
                            md = Math.max(md, Math.abs(a[i] - b[i]));
                            mb = Math.max(mb, Math.abs(b[i]));
                            mn = Math.max(mn, Math.abs(a[i]));
                        }
                        sb.append(String.format(java.util.Locale.US, " %s cos %.5f maxdiff %.3g max|cpu| %.3g max|npu| %.3g%s",
                                e.getKey(), dot / Math.sqrt(na * nb + 1e-30), md, mb, mn, bad > 0 ? " 非有限 " + bad : ""));
                    }
                } finally {
                    for (AutoCloseable c : cpuOwned) closeQuietly(c);
                }
                log.log(sb.toString());
                vals.putAll(rn);
                freeDead(p, vals, results);
            }
        } finally {
            for (AutoCloseable r : results) closeQuietly(r);
            for (String name : new String[]{"sample", "timestep", "encoder_hidden_states"}) {
                OnnxTensor v = vals.get(name);
                if (v != null) v.close();
            }
        }
    }

    private static float[] buf(FloatBuffer fb) {
        float[] a = new float[fb.remaining()];
        fb.get(a);
        return a;
    }

    private byte[] decode(float[] lat) throws OrtException {
        try (OnnxTensor in = OnnxTensor.createTensor(env, FloatBuffer.wrap(lat), new long[]{1, 4, latent, latent});
             OrtSession.Result r = NpuPipeline.run(decoder, "taesd_decoder_video", NpuPipeline.single("latents", in))) {
            float[] chw = NpuPipeline.floats(r);
            int n = size * size;
            byte[] rgb = new byte[3 * n];
            for (int i = 0; i < n; i++) {
                for (int c = 0; c < 3; c++) {
                    int v = Math.round(chw[c * n + i] * 255f);
                    rgb[i * 3 + c] = (byte) (v < 0 ? 0 : Math.min(255, v));
                }
            }
            return rgb;
        }
    }

    @Override
    public void close() {
        dropPrefetch();
        loader.shutdownNow();
        for (OrtSession s : unet) NpuPipeline.closeQuietly(s);
        NpuPipeline.closeQuietly(textEncoder);
        NpuPipeline.closeQuietly(decoder);
        NpuPipeline.closeQuietly(encoder);
    }
}
