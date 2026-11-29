package com.micklab.llamaimage.npu;

/**
 * Files for the experimental NPU video path (AnimateDiff-Lightning): weightless templates + weight
 * maps of the video UNet (8 frames x 512 px, vunet_0..n-1) and a TAESD decoder for that
 * latent size, published with GitHub Release npu-video-v8 (scripts/npu-video, workflow
 * "NPU video models"); the motion module itself comes from ByteDance's Hugging Face repo
 * (CreativeML OpenRAIL-M), pinned to a commit.
 */
public final class NpuVideoAssets {
    private NpuVideoAssets() {}

    public static final String BASE =
            "https://github.com/mmkurodan/llamaimage/releases/download/npu-video-v8/";

    /** {name, size, sha256} */
    static final Object[][] FILES = {
            {"vunet_0.map.json", 21146L, "4d4668ed0d49813ba5551873d6ab40e48aacf9b72565eb18ba1e771eb49355ce"},
            {"vunet_0.template.onnx", 98528L, "b5dfcb83938319dc53c6fbae39af11dc0ec7fb04acd5ed8970a7c98e844c4462"},
            {"vunet_1.map.json", 13587L, "75979821fcb23cb3b3b49f115faf885752484d7b73363862282a60bf130ddfac"},
            {"vunet_1.template.onnx", 64152L, "d9b7b62ce129a64c0b90c917365b04ad43bd7f1e4e7cbab036ac28eb55729684"},
            {"vunet_2.map.json", 12834L, "31ee9a900cf7f26b499fdf45ac2d3bb56d32d17213fa130fe31649e2e769313e"},
            {"vunet_2.template.onnx", 68070L, "890cfdeb1a697faf46bd63c2eb2af98a74b2347f156194d34d30057d49abd0fe"},
            {"vunet_3.map.json", 13691L, "447d65a8181d1c3719b9061d8a98e2e56c4aa05f89046e3a642d089e56ca784a"},
            {"vunet_3.template.onnx", 69340L, "7a5fcc5e8314b989f4ade47ca7605268f6217e3ed90ffcf85e946e5a55657361"},
            {"vunet_4.map.json", 12977L, "bd229c5baf70dbc67c867d12c10db74245d3b355ef178a1c14bed9b2cbc6b301"},
            {"vunet_4.template.onnx", 78370L, "78c402757af132338964c13068a75ca8fc285d544b5aa2341479ef04aeddea34"},
            {"vunet_5.map.json", 7835L, "27feccfcc0e92f530eb7db2551798827e1a0b49543dfb0f3261c2573d1477be8"},
            {"vunet_5.template.onnx", 54095L, "d71c7a4a8cf1055a5aa2ec3e722c8ccd48aaab77278cdc89d16e8675f76ecf09"},
            {"vunet_6.map.json", 7475L, "450433384a1cbacf8880823ed7ea102a5e9152ae99911e569ea1406cd0b16515"},
            {"vunet_6.template.onnx", 53446L, "0c3bbb2553a8830fde2af8433cc52201a3f96ac3dd5bfbca468113cb2e90beb9"},
            {"vunet_7.map.json", 12786L, "2a2c5af07d305a6acfe0a6ff34f2c22b8ff8b3dc745af6c8c05b0051ba79b155"},
            {"vunet_7.template.onnx", 78185L, "8206806e5a91af72d391ce7dce4a96b604e0aa10523a4255f99ae6768e5b509d"},
            {"vunet_8.map.json", 9636L, "006bf8adf0f68232bedbc2c900a69aa50e9a7612d1e2ba8ce2239ecdf34e43d3"},
            {"vunet_8.template.onnx", 59980L, "c9ba089983c440a04cf0225da78555ed40f2172e820fa4dcc690cbd6085259f9"},
            {"vunet_9.map.json", 7819L, "bab1736a9cb1a02118d67407e4f10de9b92c630cd1a1c52c1e3ea5a808e8f508"},
            {"vunet_9.template.onnx", 54015L, "ffd6555850e57f97552dba2f0e96988ef7679cd172e1fd93973c64c740cc6088"},
            {"vunet_10.map.json", 7820L, "728e583178c555c8c2984e5de4bda1b76dea70ef872b3a7641ebcda327f4eeb2"},
            {"vunet_10.template.onnx", 54048L, "bdb9d335d659b22629442c9e13b8640b114f5ae7f52a7bfd3e59ed92b4a2c133"},
            {"vunet_11.map.json", 13701L, "a7184eef840b10e7e8fa7de23f5e686c68f190b84776ebf249a573bba88c2e71"},
            {"vunet_11.template.onnx", 79820L, "ee7eefd62b3b0b810de70e5e929a25f5644749290c0ad1337cc9042595c817c8"},
            {"vunet_12.map.json", 13346L, "be23a9c9310f72b8ab9716ce51d8a4f8fc63a418cdb75aabba1e3abdbef2d9ae"},
            {"vunet_12.template.onnx", 78974L, "6e069ab821166dc116a46be90c4647d65380c96ed80215cb7e2f625662902376"},
            {"vunet_13.map.json", 13327L, "cb673a809975816719b2bd5f027018ee77d189561c81ee10e2b1f6d2d7b3ea01"},
            {"vunet_13.template.onnx", 78955L, "4a02eeab6a7510f7715dbdb3ba5c25f06a0ce793bfe8ea3540282d4ab2235b9e"},
            {"vunet_14.map.json", 13627L, "185b1e65f54e73602b32e741c3c285939fcb133209f220c11e52e7fbcea4e8e0"},
            {"vunet_14.template.onnx", 79792L, "fe74ac4b1717d31d5708414903cbcf425969ffbc55e237965521751c453bb1b2"},
            {"vunet_15.map.json", 13182L, "f184695ea2d58583660c6bc584211575040f9dd0f4c32370e81d4c6235a48efe"},
            {"vunet_15.template.onnx", 68651L, "96c3282da67d67482d38c2c0b53069b71d0a07280b9a6d29ab71752025dccf2f"},
            {"vunet_16.map.json", 13178L, "09d6bd94aaa8b45a2d7743e157b28d301cc17246bcd65446c1d8d9b798b7f6bd"},
            {"vunet_16.template.onnx", 68651L, "f7c059bcaea88b7fc069e0bace054746a0c9bf680c0de04e6085acdcd4731248"},
            {"vunet_17.map.json", 13507L, "256f4d3dae0ed82953a3f6eeedd1d16019b3627d4b9fb6d88658b23615695158"},
            {"vunet_17.template.onnx", 69473L, "98e572c5e0b6d9811c6699677d0967e2081093a9eaedc1a4329f9d175aa05232"},
            {"vunet_18.map.json", 13144L, "69f769071c5baa094dfe2dd3f3c6070179bf5ab2e995b07a72f63ddb19a1d432"},
            {"vunet_18.template.onnx", 63458L, "1720c87977c4fe4301835c5c9a72c7e3f94fa913d89c44b21e88de89f2827931"},
            {"vunet_19.map.json", 13144L, "d3e08d89fa2f6da1d8cead0dff490b48b0e8770156a76cf2074ce1b3729b0c1f"},
            {"vunet_19.template.onnx", 63458L, "b4a9a1840e888dcfc4ccdf256cb5c3c7aa22fa7e839aa0ab7e9100fb31a5475d"},
            {"vunet_20.map.json", 5789L, "a9a2f1a7832eb18dae168a5ff13bf39959e1882ba4b1ad17b46b3b2e7ddaea47"},
            {"vunet_20.template.onnx", 33151L, "a76a91352a88b6f2bb8541b1717044dcf50ede93cf813b4cce99ac84a54966f5"},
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
    static final String VERSION = "npu-video-v8/4d4668ed/8step";
}
