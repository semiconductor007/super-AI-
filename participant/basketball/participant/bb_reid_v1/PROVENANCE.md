# 来源与固定单项范围

ByteTrack/A文件复制本仓库d90ec21中的bb_low_recovery_v1，沿用FoundationVision/ByteTrack d1bf0191adff59bc8fcfeaa0b33d3d1642552a99（MIT，许可见../bb_bytetrack_v1/LICENSE）。仅在高分第一轮关联中加入外观cost，其余低分/确认/出生/输出框/XYAH不变，无GMC或场景门控。

采用BoT-SORT论文与作者NirAharon/BoT-SORT 251985436d6712aaf682aaaf5f71edb4987224bd中proximity-gated appearance思想：IoU距离≤.5且cosine/2≤.25时，将外观cost与原score-fused IoU cost取min；外观EMA .9。没有额外dev阈值搜索，不冒称完整BoT-SORT。缺失/零特征应回退原A并以全帧逐字节一致检查。

OSNet模型来自论文作者KaiyangZhou/deep-person-reid，commitf8cd150fdf77e8d9e1ed143b7f308c2c609ded50；MIT许可见LICENSE_OSNET，作者模型库https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html 的same-domain MSMT17 osnet_x0_25，输入256×128。作者GoogleDrive checkpoint SHA2566f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99。使用其严格原权重导出ONNX，未在本赛训练或把GT身份作为推理输入。运行只需要原ONNX检测器、ReID ONNX及现有NumPy/OpenCV/ORT。

性能尚待校准/开发回归，不能因作者原数据成绩宣称篮球收益。原模型、A及默认入口保持。
