# OC-SORT来源

作者仓库https://github.com/noahcao/OC_SORT，锁定8462e7e729a93ccd3bd995c0a79a890336cb3a0b（2026-10-15读取）。LICENSE及ocsort.py/association.py保持上游原字节；kalmanfilter.py仅将两个FilterPy导入指向本包辅助函数。

FilterPy 1.4.5（MIT）只抽取pretty_str、reshape_z、logpdf三个函数，保留函数原文和LICENSE.filterpy；当前SciPy支持allow_singular，设原函数兼容分支_support_singular=True。依赖与源码哈希见upstream_source.json。原始包保留在本地vendor，不安装或升级比赛固定库。

只使用OCSort.update在线接口，不使用update_public的历史补帧输出。保留默认运动参数，det_thresh=.6与当前高分界对齐。作者已提供SciPy分配后备，不添加lap依赖；完整测试中使用其SciPy分支。全部运行依赖位于参赛者代码或原有NumPy/SciPy；无experiments外部依赖。
