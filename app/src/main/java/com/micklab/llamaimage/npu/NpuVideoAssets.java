package com.micklab.llamaimage.npu;

/**
 * Files for the experimental NPU video path (AnimateDiff-Lightning): weightless templates + weight
 * maps of the video UNet (8 frames x 512 px, vunet_0..n-1) and a TAESD decoder for that
 * latent size, published with GitHub Release npu-video-v9 (scripts/npu-video, workflow
 * "NPU video models"); the motion module itself comes from ByteDance's Hugging Face repo
 * (CreativeML OpenRAIL-M), pinned to a commit.
 */
public final class NpuVideoAssets {
    private NpuVideoAssets() {}

    public static final String BASE =
            "https://github.com/mmkurodan/llamaimage/releases/download/npu-video-v9/";

    /** {name, size, sha256} */
    static final Object[][] FILES = {
            {"vunet_0.map.json", 21146L, "32196fc5bd9284531ec10367c98854e8bb5e4a25309a9dc0b063e7b7ef23b51a"},
            {"vunet_0.template.onnx", 187803L, "6b13e713534a49d060344e81beba091895bb5e655206290a5a48a94cf0490f71"},
            {"vunet_1.map.json", 13587L, "3a131e3062922abf9008841ef208950a576aed9745a5c49cf9c0a38670523be1"},
            {"vunet_1.template.onnx", 103627L, "a2575f166a9397f2052f43a79deab4d3d9155a91f36a3b4f328459968f034149"},
            {"vunet_2.map.json", 12834L, "d4b1c72f5111f44ddb376c233959a5d94544e4d8fb16ff1c16c47bebd74f91eb"},
            {"vunet_2.template.onnx", 88350L, "4c921c27c43ce49b23751b0df6bfe8a27a4a5a72be13d56895a6f5129a0f2535"},
            {"vunet_3.map.json", 13691L, "696e9c8c026203db129b50d596320ee999018a53406ac7c8832532510bd18212"},
            {"vunet_3.template.onnx", 82955L, "6717a0bd6600391f156bf090ce5698a94114d1c5922574978e933f97276a8457"},
            {"vunet_4.map.json", 12977L, "55f1cf24a1ce8cc9233413252dd8aa3172914b2353ebf4e495b46fcf92fe8a39"},
            {"vunet_4.template.onnx", 81560L, "19ada41ae6c9c141ebef85d82cbc4c7e6aec6869e0b9fce9407581ff33901447"},
            {"vunet_5.map.json", 7835L, "e0c25f71e2d00d7b16ae98fc34039cc44f90e3118891c7a6e3521266df2a045a"},
            {"vunet_5.template.onnx", 55480L, "a6a562ef5ebe1b5c021037604719cd634acb366c35c492f4d4580e6fecebebc6"},
            {"vunet_6.map.json", 7475L, "c761bf5835b5971bfcfef621dfcd9e823e830b558ad5ed5f5299389c460e19ca"},
            {"vunet_6.template.onnx", 54831L, "2d95f3c0df37b425cca9e8e208154fe41a256f9c4b7b8fee478b8a3fbc30ac14"},
            {"vunet_7.map.json", 12786L, "aca563b58962c34005541f73e3d58c4908823788fc3ba25c4316b6b1f9885a7c"},
            {"vunet_7.template.onnx", 81375L, "1a0b590c3f378b68aa55bc2f122fcd72a1232a147112a2416df59556cf297a10"},
            {"vunet_8.map.json", 9636L, "913fda0c88195945e48619eb4fe245115519d17ab50cf665ee541647f6838cba"},
            {"vunet_8.template.onnx", 61365L, "498c7c9dddc7de0e6b332a6bb79711db81829b3fb480fb86b266c1f7e08856e5"},
            {"vunet_9.map.json", 7819L, "cea03a6897049cae5f64f6bb8d3cf986d203c5e8e9541012c1defa521daf2160"},
            {"vunet_9.template.onnx", 55400L, "7a6ca9bee1026090e2d253f5680b7893bc93562c244393ac105db49f9fba27da"},
            {"vunet_10.map.json", 7820L, "a95530120fe771aa78f73337c4e362424f829f3312aa43e2f5d516e9b4099579"},
            {"vunet_10.template.onnx", 55433L, "b816ca6231f71d557aa00e11c44f9d4fbe48aa7eaaebd842371d226361dc3422"},
            {"vunet_11.map.json", 13701L, "7177c49f92cef13a004e4dd348111d10fc1597c95403b6c204652f476d95aac5"},
            {"vunet_11.template.onnx", 83010L, "5252bfdcbf9a1b85c157684624ab4691dc9e0c02206da9bc021a4c9b37c20bed"},
            {"vunet_12.map.json", 13346L, "90fbe13af23b22390d5d773e3ca6d2328896cc844938f70ab623ca2a8038b6ed"},
            {"vunet_12.template.onnx", 82164L, "971a51c25acfcdcd10dedb54c6785787a2491d5c0f1f0d39862a7e6d35e9d527"},
            {"vunet_13.map.json", 13327L, "0a1135844e72dd604b8ca47328f159888b42f774dbe58e62399c1c023aaabae8"},
            {"vunet_13.template.onnx", 82145L, "2267e4ff30b66e1e9801c7f8b60c295e90ee50286c1ff97317faa49c1ec0ded2"},
            {"vunet_14.map.json", 13627L, "95795c38c26be9c1a89d41bd879e1dde534cc9f2570f4bc2d169a0caf7bc2881"},
            {"vunet_14.template.onnx", 89723L, "0fe8fd6b3a32ce43b306bfbb04759084340a583c6ff6ecfa629f0d17d17dc1fe"},
            {"vunet_15.map.json", 13182L, "504c75469233d482035a10a326680d7a800d5279a27423093dbbd51a3a04ed17"},
            {"vunet_15.template.onnx", 88923L, "822aa5fbfe668b268cd451c5751ce545f820c456964ac8dda353da5f26e4f52e"},
            {"vunet_16.map.json", 13178L, "cd78045c4b18f5b0ffb94019ab5a08d4f8654b95b59a6fcab39361359cb46b02"},
            {"vunet_16.template.onnx", 88923L, "fb560463c8a01956680248d6c81c129f5ce9eaf501c524bd794de26f0b338552"},
            {"vunet_17.map.json", 13507L, "8307f03ad887f2842b3b5edd4152d3d752846e5374c36034b934408b3aa1f7cb"},
            {"vunet_17.template.onnx", 116830L, "4d08e69502bc908ef535e94bcf0d4fac7e64cc52a302852a97335e6934a16735"},
            {"vunet_18.map.json", 13144L, "707aa84e31d9b76d2eeacc1c3b26f8d91a44a062183495015a4781d248e66b8a"},
            {"vunet_18.template.onnx", 123670L, "f3573a49faf9aef247004cd06bb670c934cfdf4629b84ea1b88f54e58aa55e96"},
            {"vunet_19.map.json", 13144L, "d6b9cc29f5aae2e651b94d882c17f5549cbd5b9c8debb289d405006d23ff3fd0"},
            {"vunet_19.template.onnx", 123670L, "d84bded3327713643e3e4b235219191b7438b9aa41b6851f737fbb617d217626"},
            {"vunet_20.map.json", 5789L, "424edcd40ec8146be936119fba702987d8490a97d4dd038e0db2658a90d6b58b"},
            {"vunet_20.template.onnx", 64057L, "0cf69da38364eb24f696964cede1e2ffc9fab0334a86280f7f445eb875f59381"},
            {"taesd_decoder_video.onnx", 2468499L, "335b598519c237078228977673f6063fff3646ac65ae6555e0081716210379c1"},
            {"video_parts.json", 1715L, "707850484b0926cf61c1531bdedb35ff98b5015ae24b05ca005d49623a45d5ad"},
    };

    /** Steps of the motion module below (the sampler must use the same count). */
    public static final int STEPS = 8;
    // 8-step model: same 567 tensors / shapes as the 4-step one (same templates), more detail and
    // motion (2026-11-29 host comparison at 256 px); sampling 8 x ~1.8 s on the HTP.
    static final String MOTION_NAME = "animatediff_lightning_8step_diffusers.safetensors";
    static final String MOTION_URL = "https://huggingface.co/ByteDance/AnimateDiff-Lightning/resolve/"
            + "027c893eec01df7330f5d4b733bc9485ee02e8b2/" + MOTION_NAME;
    static final long MOTION_SIZE = 907702248L;
    static final String MOTION_SHA256 = "849e93641e2ae7dde37fb312747a5e8671920bddf5a8d27757ac7b1699571a96";

    /** Identifies the asset set; part of the "built" stamp so a new set rebuilds the video model. */
    static final String VERSION = "npu-video-v9/32196fc5/8step/qnn2.52";   // QNN change: recompile every part;
}
