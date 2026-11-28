package com.micklab.llamaimage.npu;

/**
 * Files for the experimental NPU video path (AnimateDiff-Lightning): weightless templates + weight
 * maps of the video UNet (8 frames x 256 px, vunet_0..n-1) and a TAESD decoder for that
 * latent size, published with GitHub Release npu-video-v7 (scripts/npu-video, workflow
 * "NPU video models"); the motion module itself comes from ByteDance's Hugging Face repo
 * (CreativeML OpenRAIL-M), pinned to a commit.
 */
public final class NpuVideoAssets {
    private NpuVideoAssets() {}

    public static final String BASE =
            "https://github.com/mmkurodan/llamaimage/releases/download/npu-video-v7/";

    /** {name, size, sha256} */
    static final Object[][] FILES = {
            {"vunet_0.map.json", 21146L, "1d30f6a32f054cca62088c2bda25cfbddc406303c914aa66abd22e5e14c71ccb"},
            {"vunet_0.template.onnx", 167004L, "3dd7262b45b8ab82020a9b5e55491e217542be2a9083cd60a573d78b1b71d98a"},
            {"vunet_1.map.json", 13587L, "98309bfdca6b2a2ba5a386e36169041073acd6aa3377608888415705c98595b5"},
            {"vunet_1.template.onnx", 132629L, "3a413aa234b9480d8d52add2f49985976da7ae03e0aa56b38fb534a8a3f4952a"},
            {"vunet_2.map.json", 12834L, "be1fefb0c8a400400baeb300758eafbebb49b96024c6d0a040287c55fca1a81e"},
            {"vunet_2.template.onnx", 136547L, "40dff390588d50cfb4a1edc8aecd953c9479f57014bf0f8759f2c71b3c09e196"},
            {"vunet_3.map.json", 13691L, "2332bd91a5b027ac96971bc1b2e2cdc7296c9a7c3db7adbf27184ab017e39235"},
            {"vunet_3.template.onnx", 137817L, "1f6681460693cb6bbd7f0c5e4812220cd6c12826a67cc4c679a33da53c726cf4"},
            {"vunet_4.map.json", 12977L, "a1e1f2549c3e845251fc3976fa4141e9169f685479428e2f7eca867f61ecf938"},
            {"vunet_4.template.onnx", 146847L, "de9354bb89556f75ca9f65a44e1fd211793a47c47062cc239bd5e7e11f8ed1cc"},
            {"vunet_5.map.json", 7835L, "e352611142a3783f5520fd8204d1519cd5981f0f033d6352e44b75f6bbee5185"},
            {"vunet_5.template.onnx", 122574L, "560d5342f9c4467806adfcf6e55fe7d0e4d805cd7e3a8651617fc7cf72c78aa2"},
            {"vunet_6.map.json", 7475L, "c95b7ee7ebf3037f570cca5cb10748e2ab19164f67c7407cfcbfc4aacb4c31fb"},
            {"vunet_6.template.onnx", 121925L, "0e30a17eea7ea3ddc9da37df9c31a42ac95872cad438931fac56c33e65dbd4d0"},
            {"vunet_7.map.json", 12786L, "798e23fe6980b2ac900c2670c3046ecdad11f7614c035ca6775905b77b6e029d"},
            {"vunet_7.template.onnx", 146662L, "2f135d4f08d535218c4c88aea8da148506b20a84773c672ef77e84bd5e352e52"},
            {"vunet_8.map.json", 9636L, "c6b14924cbe29562fa6209926f40374e9397268177010bdb77010c900d965fbd"},
            {"vunet_8.template.onnx", 128459L, "7c54d4cf73a5287083af3edb7f7bca4057c16e0857e4e8b446ce8992ac669a11"},
            {"vunet_9.map.json", 7819L, "fb3642ee5c2d6af1685af862d01ff7572a78f76e184aeddef82778b16201489a"},
            {"vunet_9.template.onnx", 122494L, "788c85c12fa222f6fad847b6f3ae3ef4adb659f90d06937ab30ebaa8734bd33d"},
            {"vunet_10.map.json", 7820L, "49e58298d96be14111a69ff1927784309659cb8eb984453b02e0b205267fcc79"},
            {"vunet_10.template.onnx", 122527L, "ae5fefa742ca58ad3564785384ba0c270b623a941f4d492d2778dbdfe78ba08c"},
            {"vunet_11.map.json", 13701L, "29775ae637a06283003d49d943012b090676460c9cbb1a19c163537907cf145b"},
            {"vunet_11.template.onnx", 148297L, "9774239ab73bea2c68a8f9ee51b5f07868c1c19fe81799b588a4f1fbffa9f2fe"},
            {"vunet_12.map.json", 13346L, "992f7135d817e5eef97e699653afd3db002a1e28944a411cb5191736cc7f1230"},
            {"vunet_12.template.onnx", 147451L, "658f4179f13a1285e6e3308ce801c00da7cf9aa5d97f701f78777bac09f5924b"},
            {"vunet_13.map.json", 13327L, "2f5b619a7b5176525e030a7a78763abffae4ddb1a3d57258e91de837af9da787"},
            {"vunet_13.template.onnx", 147432L, "4023031f12433aa2929e90a8c9329180da268555dc7946cac07b84349e4dc608"},
            {"vunet_14.map.json", 13627L, "99892025277c9a065e901ad094ed404d1a82a471cda279c8950d989ace1cb8c6"},
            {"vunet_14.template.onnx", 148269L, "b64a5ea5e6fd6f8304eb5a48eecb96d4626b26ab78c8e9cfb817abcbadc93958"},
            {"vunet_15.map.json", 13182L, "58bbb2b76096e2db33024afc395c976db6a855df7e03bb00c0ad3a60f88c0bb1"},
            {"vunet_15.template.onnx", 137128L, "32efbac6f96389eff7b7ba31f3e7fc98f6546e4843d5128c02e4f55e0dbb644d"},
            {"vunet_16.map.json", 13178L, "808fa64a46df4f176b8a0c317603aa443d3da0b032182b5722e225bc69a323c5"},
            {"vunet_16.template.onnx", 137128L, "b1cf0b47f91d59c3136e30aad8cfdf0d952406a41a78b53571ffcfbd3ed9218f"},
            {"vunet_17.map.json", 13507L, "4e804d7b85b19c3dacefe8ecceaa7918b170c50130c9dbaa4da94bd4449fbd51"},
            {"vunet_17.template.onnx", 137950L, "d427e4f0e804cd6d8d3706c7b6801100ff9ca04ff81ecde9c53fcdb6c034034a"},
            {"vunet_18.map.json", 13144L, "9d9f418d797d97241c22f8eabdc8c74e9172c6b7f479a1d571c2accfe710a78a"},
            {"vunet_18.template.onnx", 131935L, "9114bd857b620f85f7813b1c2f46405a019df94acad096551a480cb428629d17"},
            {"vunet_19.map.json", 13144L, "e9bedecda7c822ac2b6e9a6a001631a91d629b7875b198eb0a61d52c9e25753f"},
            {"vunet_19.template.onnx", 131935L, "52d37a7395ca4d3edfea5a3ac8770641ea2341318163718f5dc6f80d8e8d2211"},
            {"vunet_20.map.json", 5789L, "a6a6f6e2de542ca639495e2e3c35fef19e2541603d85147c5d9e15aac3733b61"},
            {"vunet_20.template.onnx", 101630L, "cadf90d5abc3bc5bb86231629722d7fc62524d043c24a44c588c5cfcf8fb31a5"},
            {"taesd_decoder_video.onnx", 2468499L, "f8348237cea3977d601d64740a1ba01fbe703b0ce4615f3950c9b0c915480667"},
            {"video_parts.json", 1715L, "4a957174ae65847ef6c469b125853a03a5e74b2d0f8bc96d3af11e46e7d0b6fc"},
    };

    static final String MOTION_NAME = "animatediff_lightning_4step_diffusers.safetensors";
    static final String MOTION_URL = "https://huggingface.co/ByteDance/AnimateDiff-Lightning/resolve/"
            + "027c893eec01df7330f5d4b733bc9485ee02e8b2/" + MOTION_NAME;
    static final long MOTION_SIZE = 907702248L;
    static final String MOTION_SHA256 = "8f3330914edd8fc2ee5659e6944323858feb0ec21cc913789202d043f69b5e17";

    /** Identifies the asset set; part of the "built" stamp so a new set rebuilds the video model. */
    static final String VERSION = "npu-video-v7/1d30f6a3";
}
