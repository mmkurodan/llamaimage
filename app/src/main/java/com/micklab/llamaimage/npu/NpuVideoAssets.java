package com.micklab.llamaimage.npu;

/**
 * Files for the experimental NPU video path (AnimateDiff-Lightning): weightless templates + weight
 * maps of the video UNet (8 frames x 512 px, vunet_0..n-1) and a TAESD decoder for that
 * latent size, published with GitHub Release npu-video-v11 (scripts/npu-video, workflow
 * "NPU video models"); the motion module itself comes from ByteDance's Hugging Face repo
 * (CreativeML OpenRAIL-M), pinned to a commit.
 */
public final class NpuVideoAssets {
    private NpuVideoAssets() {}

    public static final String BASE =
            "https://github.com/mmkurodan/llamaimage/releases/download/npu-video-v11/";

    /** {name, size, sha256} */
    static final Object[][] FILES = {
            {"vunet_0.map.json", 2980L, "00e7c87f33e719515b6ce9bc8ac247f5500486c5655c6d6dec4b82d3ce225539"},
            {"vunet_0.template.onnx", 12642L, "99fe04a408ddb79ec22debcc3dae073423e5ced044c9440726f9a3a3c2538e5d"},
            {"vunet_1.map.json", 5494L, "2e0650301c6a68971fb248201cf707f4d32453e9aed4af73efce3bcaa3798fff"},
            {"vunet_1.template.onnx", 27398L, "ae4562456ae2da620fce17a2bdd5f05a03afa12e4a19e0a4d1beaadc08c30875"},
            {"vunet_2.map.json", 7336L, "a709d7fef404071571221b9fe96446cb97fd597633b5525c21b2632258718a31"},
            {"vunet_2.template.onnx", 68891L, "0203c985c7cceed9379273026910fadcfe7d2d09910a262e6652fe1f162e90d2"},
            {"vunet_3.map.json", 5494L, "2705cf8f0cb04f3f2b74125a1b16813e3b3330e3f40a6644fb1ed3f8271a544c"},
            {"vunet_3.template.onnx", 27398L, "77296bb064db6b89145108a29186ecd33721b47b08ee0a698018a4d3c77185cb"},
            {"vunet_4.map.json", 13587L, "ffa6a39c57df58fc03701cb615f804b322aedc087dc72f24d96ddd35f93133bc"},
            {"vunet_4.template.onnx", 103627L, "2536320d458ba1066674624933bd2c4f8a49986f860af2058bbf8196119543c8"},
            {"vunet_5.map.json", 12834L, "64534dc76697c72124d83d768b1b3fc67bc66794cc4f5d667fa09df1df3f3ea4"},
            {"vunet_5.template.onnx", 88350L, "04a1b4fca0a9a38cb88a935c4f2bac8ab61495191df62dd2cd665a94f330d141"},
            {"vunet_6.map.json", 13691L, "5b04547ad477875f462b869ac80e19fc030fe25140e52f40fa9a00c1661f395d"},
            {"vunet_6.template.onnx", 82955L, "354d213b0bccbf0c5c835ea12ef1511a850a4f26798bfbce9a9cb04e7f1cf852"},
            {"vunet_7.map.json", 12977L, "586471cdf005aea6035df09c458c1ed5240a6f0c0df36e5d70c2d965dbaf477b"},
            {"vunet_7.template.onnx", 81560L, "fcd97546602863f67f692d311fd430a5a6c3c6798b1931b4040087106200f9df"},
            {"vunet_8.map.json", 7835L, "b3a6869174d23126330e7a4ba854f16e3fcdc2518eff05d89c21c2a4cf55e453"},
            {"vunet_8.template.onnx", 55480L, "fb9ab43e697df3157e7be826a43a3587e0cbcce3afc68b5acff88154f31985f2"},
            {"vunet_9.map.json", 7475L, "690d8aa0b0ac4965bc3132abbec478f4fb24a81dc249e49f63f93a927e3fd79c"},
            {"vunet_9.template.onnx", 54831L, "b3cac6205bbca93d63605f5384cd937da5a42750b861fef2baa4e171b822a6e8"},
            {"vunet_10.map.json", 12787L, "dd55def3094927b37e9861e3fa188dcf631d03094df120fe82c8bbcf127b98d8"},
            {"vunet_10.template.onnx", 81437L, "a553323f061b5bdd40621953d021b65546dcc23f60dc3ecf3b32e6bf086c5cc0"},
            {"vunet_11.map.json", 9637L, "72f847cb22714091d4d2a933d1d399371560f71d4e760f799d657a3fad9c396e"},
            {"vunet_11.template.onnx", 61414L, "448a74b2b008a3aabeb295c71b9488faa4c5f0c9b71eb623dbfbd1b03cf56639"},
            {"vunet_12.map.json", 7820L, "e532a9bf71182fe0ab8aa88eaa814913267621540af6fe14b6f69b3c741b1db8"},
            {"vunet_12.template.onnx", 55439L, "6f46f83738072126e9ca8e6539b3a6fd65944be536fa765c12174e0c9671a883"},
            {"vunet_13.map.json", 7820L, "970fe28f2eb5fc4cf57cc7c2bf27a169dddd9cccdc2de5edc6ea7c67ec001a30"},
            {"vunet_13.template.onnx", 55433L, "4e20283c7f7f9e0d9444774a92f51e3e97f3965978de30fb6c2118c1ab270a06"},
            {"vunet_14.map.json", 13701L, "7671600a725e1e12aea91fdbaab2b5697f02c617ffef27b72ad7b8495a4452c3"},
            {"vunet_14.template.onnx", 83010L, "a9692e3a7eef93d7fb03734f182c0925aaa9691ea1e523bb7fb9a7223efb2a0e"},
            {"vunet_15.map.json", 13346L, "3ecd553926e76f965316b54bf12d1a5929883c9639a55452b922f02c864aadee"},
            {"vunet_15.template.onnx", 82164L, "a0b71eb0105003aaf28db85a64feb6e806d3a906f858cba9b099798746510063"},
            {"vunet_16.map.json", 13327L, "bebf8e94cac656ad1fbafcc8a309db500b8af3ae4f1ba23fe19d26f8652b990e"},
            {"vunet_16.template.onnx", 82145L, "b83e67d416e5a9f55f3273332fbcd18919c837831e118216cee7aceaf4e0d1ed"},
            {"vunet_17.map.json", 13627L, "0b4c4bf7d7991a2045f6721c07081b2840a44a82593081797ce7ad6267af6f14"},
            {"vunet_17.template.onnx", 89723L, "8a670a1ae85a13a07dcf98bc2dd69d20291ef2d42c2e06e49661dc5dedb4ab20"},
            {"vunet_18.map.json", 13182L, "fb9065fd05cd126e49ace1f9f93ca303e76a026d6c02c7b882be63df638649d8"},
            {"vunet_18.template.onnx", 88923L, "3e66c0fc9920501e0b09e74a7611451ffc3b64a42af040318fa2fe95f426ab44"},
            {"vunet_19.map.json", 13178L, "bf350d712f3264584db5e515e0e49cd84fccbac4ce72480cdb23e4d6a07451d5"},
            {"vunet_19.template.onnx", 88923L, "47336865d3f38545ca4f64e354173964d19a28ee389f48ce3aa14e759b475fc5"},
            {"vunet_20.map.json", 8071L, "931232b1b7a903ec354a23c2718dc48a31fc94ec7394b2c8e31ed289c096e327"},
            {"vunet_20.template.onnx", 62557L, "c6a2d60d54fd15607b9751ed7cf27ed387cf6146e4ad352dedd293c7c8cc9cde"},
            {"vunet_21.map.json", 5493L, "971415b792584deb3f2d1605e9080c1d83c0cf70d53938a0410738a3047ecf38"},
            {"vunet_21.template.onnx", 27389L, "5ca9a18c13f5e0941b6f1053132eb67a68997dcc0795b796f57d042d30c83649"},
            {"vunet_22.map.json", 7696L, "31e6bc4054092b042a2b578fb392c686b5983e5fc460481f1d58449d2248c5a9"},
            {"vunet_22.template.onnx", 69509L, "109f2c308e2d5966da9391159644238b575c9544211f9a8f96c1bf9fc6bfc347"},
            {"vunet_23.map.json", 5519L, "746c1b7f7bce17be7b1bbf61ab238c632292c3508363f7159f670dd8978b087a"},
            {"vunet_23.template.onnx", 27389L, "d2db6693142d7f2b308efe33bfc4c4f27c1b6727ecc58e0372f7f83afc540983"},
            {"vunet_24.map.json", 7696L, "f34820af2a0b150928c6228d50212edb207aa89c56764d9204bdbb43b63228d1"},
            {"vunet_24.template.onnx", 69509L, "023db33a3fcf2f9c6e2294665905343fa9ccc6ccf78c90007436acfe551e7380"},
            {"vunet_25.map.json", 5519L, "cb801b608e9d90c8dcc95b7464d60120c10ea864830dcf2bc98f8a82d76fb643"},
            {"vunet_25.template.onnx", 27389L, "66a63dc929eda5e41d0cf77f8a0774ba2c32465a9b0f21bedff7d9808aec4207"},
            {"vunet_26.map.json", 5789L, "17fe0dce29de5f4a933e35c883a78ed3e7356c224017127594f60be87dc1696b"},
            {"vunet_26.template.onnx", 64057L, "3d2855cff76d2245e972cf6a2ed1e7a58418ca4744ad37c161b0e0c385dfbe6f"},
            {"taesd_decoder_video.onnx", 2468499L, "335b598519c237078228977673f6063fff3646ac65ae6555e0081716210379c1"},
            {"video_parts.json", 2127L, "754e51fc1a2f98ad0cc7ce0d9bb39d78c5d48a4374171b44725fcbc54ffc5815"},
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

    /**
     * Camera motion LoRAs (guoyww/animatediff-motion-lora-*, diffusers format, 77 MB each), merged
     * into the motion module when the video UNet is built: {id, label, HF revision, size, sha256}.
     * CI (Java CPU, 2026-12-01): zoom-in / pan-left give clear camera motion at full quality.
     */
    public static final String[][] CAMERAS = {
            {"", "なし", null, null, null},
            {"zoom-in", "ズームイン", "6a8aaab901694b3f9b6a1e5fb54d7e19bc4a3b0d", "77387320", "d589471a1c4048c4d3f1526ab29a3ddb6177eb3dcc336502d084285a09600396"},
            {"zoom-out", "ズームアウト", "68f1d1832ed2ab77a635dc19c60a260fb6bc3fda", "77387320", "70859099d5acf752b4a172cd5ca9da100eb9e4f7d487a32cfeb6272924d94cf8"},
            {"pan-left", "左へパン", "57c8d50da6d779dd5c3135ad16fcb86eb1ef158f", "77387320", "91c587751d6ce183f1d887b0685e137cd506fe57fbdbf73c2c957f608723c6d8"},
            {"pan-right", "右へパン", "cbca17e1fc506ace6b9d943d4a3371d1270f6479", "77387320", "f86c289d8971f61730abc5609fd07aa9ff3439b47e02e39f0c4f55755b7c445d"},
            {"tilt-up", "上へチルト", "c3908a3c2ee00f43f8f1f650083408ca922af56f", "77387320", "39cb2ad5e115102863c283ed827101596a1318316ede9dbe8d420482715f2a41"},
            {"tilt-down", "下へチルト", "81bfb4ddcc2d8d69c91c442c17ce7c2ab355a5fd", "77387320", "22c31ad2e21f04c80296fd72dadc3645752a54fd80bd661d870f412291d9fc7d"},
            {"rolling-clockwise", "右回転", "c7cb166bc8f55cbaa9ee1abe1dfbe53fa05b9905", "77387320", "0a4bb44a4b078721db3749aaa12f9c4fd0f360f82a7876be327d70ec3ad5d330"},
            {"rolling-anticlockwise", "左回転", "f1452d0719ec533bf236dffc3c68f1722245fa1c", "77387320", "8dea8feb847aeea91959e2d9f316ca97238b09e0ce01fbc8f7e1c4c534edfc29"},
    };

    public static String[] camera(String id) {
        for (String[] c : CAMERAS) if (c[0].equals(id == null ? "" : id)) return c;
        return CAMERAS[0];
    }

    /** Identifies the asset set; part of the "built" stamp so a new set rebuilds the video model. */
    static final String VERSION = "npu-video-v11/00e7c87f/8step/qnn2.52";
}
