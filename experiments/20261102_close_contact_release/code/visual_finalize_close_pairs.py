"""Persist the agent's actual visual review; not an automatic truth-labeler.

Findings below were entered only after viewing every overview and native-pixel
crop page with view_image. Re-execution reproduces this written review, not a
new independent visual judgement. No annotations or candidate settings change.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from visual_extract_close_pairs import EXP, OUT, sha

REVIEWS = {
    "00_005": {
        "event_pair_status": "uncertain_partial_occlusion",
        "confirmed_observations": [
            "F43–46 可见球从远端向近端飞行；F47–49 的关键区域与近端球员头肩重叠，不能连续追踪球与台面的关系。",
            "F50–54 可见回球向远端飞行，远半台附近的轨迹变化与第二个区间相容；之后远端球员继续回击。"
        ],
        "uncertainty": "两次不同落台的标签在回合上下文上合理，但第一事件的触台瞬间受遮挡，不能仅凭这组图把 [46,48] 独立确认为精确触台区间。第二事件有拖影，也不硬选单帧。",
        "suspected_label_problem": None,
    },
    "14_007": {
        "event_pair_status": "two_distinct_contacts_visually_supported",
        "confirmed_observations": [
            "F57–63 球从远端落向近半台，在 F61–62 附近由下落走势转为离台走势；近端球员随后挥拍。",
            "F65–70 回球到远半台，球的高度走势发生另一处变化，随后向远端球员上升；两事件之间存在近端球员的回击，支持它们是两个不同触台。"
        ],
        "uncertainty": "支持既有两个事件及区间的近邻关系，但单视角的透视、有限曝光时间和球像素大小不足以把接触瞬时硬定为某一帧；第二事件尤其不根据图像平面最低点直接取帧。",
        "suspected_label_problem": None,
    },
    "15_001": {
        "event_pair_status": "uncertain_motion_blur",
        "confirmed_observations": [
            "F47–53 可见球向近端右侧移动，近半台边缘附近存在明显长条拖影；F53–55 近端球员完成回击。",
            "F56–60 可见球转向远半台，之后远端球员接球；F57/F58 视觉内容很相近，但导出的整帧 PNG 哈希并不相同。"
        ],
        "uncertainty": "回合上下文支持两个不同事件的解释，原 [51,52]、[58,59] 未见明确矛盾；然而球拖影和相近帧限制了触台转折的独立判定，因此本记录不把该对升级为已确认的精确区间或帧。",
        "suspected_label_problem": None,
    },
    "16_001": {
        "event_pair_status": "two_distinct_contacts_visually_supported",
        "confirmed_observations": [
            "F36–43 可连续看到球向右半台运动，F40–41 附近接近台面后离开；F43–45 右侧球员挥拍回球。",
            "F45–51 可见回球跨过球网到左半台，在 F48–49 附近再次靠近台面后向左侧球员离开；两次轨迹变化和中间回击支持两个不同触台。"
        ],
        "uncertainty": "这是四例中较清楚的机制材料，支持原区间对应两个近邻触台；球仍有拖影，物理接触可发生在两次采样之间，不能把 F41/F49 写成新精确真值。",
        "suspected_label_problem": None,
    },
}


def main():
    analysis=EXP/"analysis"
    analysis.mkdir(exist_ok=True)
    jsonpath=analysis/"visual_close_pairs_v001.json"
    mdpath=analysis/"visual_close_pairs_v001.md"
    if jsonpath.exists() or mdpath.exists():
        raise RuntimeError("Preserve existing visual review")
    mappingpath=OUT/"frame_mapping.json"
    croppath=OUT/"crop_mapping.json"
    mapping=json.loads(mappingpath.read_text(encoding="utf-8"))
    crops=json.loads(croppath.read_text(encoding="utf-8"))
    crop_by_id={c["video_id"]:c for c in crops["cases"]}
    result={
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "reviewer":"agent /root/release_visual_check; no independent human adjudication",
        "method":"Actual view_image inspection of all 12 full-scene overview pages and all 12 native-pixel table/player crop pages; 69 distinct native source frames",
        "selection":"Fixed before new candidate results: the four pre-existing rally/rally pairs whose label intervals necessarily imply a frame gap below 10",
        "scope":{"development_videos_opened":4,"protected_media_opened":0,"displayed_native_frames":69,"source_frames_decoded_for_integrity":703,"training_runs":0,"model_runs":0,"new_truth_labels":0,"old_gt_modified":False,"runtime_modified":False,"candidate_parameters_changed":False,"added_to_effectiveness_scoring":False},
        "source_sha256":{"frame_mapping":sha(mappingpath),"crop_mapping":sha(croppath),"review_script":sha(Path(__file__))},
        "conclusions":{"pairs_visually_supporting_two_distinct_contacts":2,"pairs_retaining_event_interval_uncertainty":2,"exact_contact_frames_newly_certified":0,"definite_or_suspected_label_errors_identified":0},
        "limits":["目的性选取的四例只能诊断机制，不能估计收益、FP 或泛化表现。","这里的视觉支持是 agent 的有限视觉判断，不是完整连续 GT、人工复核或比赛评分。","未发现明确标签问题不等于证明全部标签正确；未确认的遮挡/拖影不能填成确定真值。","小于10帧的数值范围仍来自既有区间；所有秒数由实际 PTS 读取，不按固定25FPS推算。","不根据这四例修改本轮候选阈值、冷却值、结构或评价规则。"],
        "argv":sys.argv,
        "cases":[],
    }
    lines=["# 预先选定四组近邻触台的有限视觉核查", "", "本地核验日期：2026-11-02（Asia/Shanghai）。执行者：agent `/root/release_visual_check`。", "", "**结论：2 组在事件层面获得较清楚的视觉支持，2 组保留遮挡/拖影导致的不确定；没有新增精确触台真值，也没有发现足以提出具体标签纠错的证据。**", "", "## 范围与证据边界", "", "固定范围来自上一轮既有的 4 对 rally/rally 且区间必然小于 10 帧的标签，选例在新候选结果之前完成。只打开当前开发 121 中这 4 个原生视频；未打开保留 33 的视频或标签。", "", "实际通过 `view_image` 看过 12 张完整场景联系表及 12 张原像素裁剪联系表，覆盖 69 张原始帧。四个 MP4 的 SHA256、全部解码帧数/尺寸及真实 PTS 均与 frozen native121 索引一致。帧号为 0 起始显示顺序，不再减一、不重采样、不按名义帧率推时间。裁剪只截取原始 RGB 像素，未增强、补帧、加球位置叠层或调用模型。", "", "这里是 agent 的有限诊断复核，没有独立人工裁决。这 4 例不进入本轮效果评分，不据此调整候选参数。", "", "| 视频与事件 | 原区间 | 从原区间得到的间隔 | 视觉结论 |", "| --- | --- | --- | --- |"]
    short={"uncertain_partial_occlusion":"保留不确定：第一事件遮挡", "uncertain_motion_blur":"保留不确定：拖影、相近帧", "two_distinct_contacts_visually_supported":"支持两个不同触台；精确帧不确定"}
    for case in mapping["cases"]:
        vid=case["video_id"]
        pair=case["source_pair"]
        frame_by_id={f["native_frame_id"]:f for f in case["frames"]}
        interval_pts=[[frame_by_id[f]["pts_seconds"] for f in pair[side]["native_interval"]] for side in ("left","right")]
        row={"video_id":vid,"source_pair":pair,"source_interval_pts_seconds":interval_pts,"media_sha256":case["source_media_sha256"],"inspected_frame_interval":case["extracted_interval"],"inspected_pts_seconds":[case["frames"][0]["pts_seconds"],case["frames"][-1]["pts_seconds"]],"viewed_overviews":case["overview_sheets"],"viewed_native_pixel_crops":crop_by_id[vid]["images"],"exact_contact_frame_ids":None,**REVIEWS[vid]}
        result["cases"].append(row)
        lines.append(f"| {vid} {pair['left']['event_id']} → {pair['right']['event_id']} | {pair['left']['native_interval']} → {pair['right']['native_interval']} | {pair['minimum_possible_frame_gap']}–{pair['maximum_possible_frame_gap']} 帧；{1000*pair['minimum_possible_pts_gap_seconds']:.2f}–{1000*pair['maximum_possible_pts_gap_seconds']:.2f} ms | {short[row['event_pair_status']]} |")
    for row in result["cases"]:
        lines.extend(["",f"## {row['video_id']}","",f"查看原帧：{row['inspected_frame_interval']}；PTS：{row['inspected_pts_seconds']} 秒。原标签区间对应 PTS：{row['source_interval_pts_seconds']}。", "", "已经在图像中看到：", ""])
        lines.extend("- "+s for s in row["confirmed_observations"])
        lines.extend(["", "仍不确定："+row["uncertainty"], "", "标签问题：本次未见足以提出具体纠错的证据；保持旧标签原样。", "", f"媒体 SHA256：`{row['media_sha256']}`。", "", f"联系表：`runs/visual_close_pairs_v001/{row['video_id']}/overview_01.png` 至 `overview_03.png`；原像素裁剪为同目录 `crop_01.png` 至 `crop_03.png`；单帧原图在 `frames/`。"])
    lines.extend(["", "## 对下一步的作用", "", "14_007 和 16_001 为“同一回合中两个真实触台可能很近”提供更具体的视觉机制支持，尤其 16_001 中间回击清楚。它们不直接证明某个候选能正确补回触台，也不能回答放松门控会增加多少误报。00_005 和 15_001 显示为何触台时刻应保留区间和不确定性：遮挡及长条球影不能靠已有标签或预测点硬补成精确帧。", "", "下一步仍按预先冻结的规则、同输入缓存对照及既有覆盖边界判断候选；这四例仅作说明材料。本记录不改旧 GT、不生成新 GT、不改变运行入口，也不选择参数。", "", "## 可追溯文件与复现", "", "- `code/visual_extract_close_pairs.py`：原视频哈希、帧数、尺寸与 PTS 核验；提取有限邻域。", "- `code/visual_crop_close_pairs.py`：手动从总览确定台面/球员矩形，保留原像素裁剪。", "- `code/visual_finalize_close_pairs.py`：记录本次已实际看图后的文字判断；重跑只复现记录，不代表重新视觉裁决。", "- `runs/visual_close_pairs_v001/frame_mapping.json`：每张原帧的源帧号、整数 PTS、time_base、秒数、路径与 SHA256。", "- `runs/visual_close_pairs_v001/crop_mapping.json`：裁剪矩形与联系表 SHA256。", "- `analysis/visual_close_pairs_v001.json`：结构化诊断结论。", "", "执行环境：本机 Python 3.13、复用 event-pilot-deps 中 PyAV 17.1.0 / NumPy 2.4.3；没有新安装依赖。各完整 argv 在相应 JSON 内。未运行模型、训练、SSH 或新 GPU 推理。", "", "原提取目录禁止覆盖；三个脚本完成后均退出 0。媒体和联系表保留本地，通过路径/哈希关联，不纳入团队 Git。"])
    jsonpath.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    mdpath.write_text("\n".join(lines)+"\n",encoding="utf-8")
    status={"status":"complete_limited_visual_diagnosis","exit_code":0,"model_runs":0,"training_runs":0,"cases":4,"displayed_native_frames":69,"exact_contact_frames_newly_certified":0,"evaluation_score_generated":False,"diagnostic_report_sha256":sha(jsonpath)}
    (OUT/"run_status.json").write_text(json.dumps(status,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"json":str(jsonpath),"sha256":sha(jsonpath),"markdown":str(mdpath),"conclusions":result["conclusions"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
