from memorymovie import *
import zipfile,hashlib,json,html
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
desc={'blocks':('积木 · 单色材质','几何与轨迹沿用已检查的网格。Qwen 选择只校正纯色表面，用正面色估计本征色。红块顶面与正面的 RGB 中位色欧氏距离从 109.9 降至 4.7。这是材质一致性检查，不能替代颜色真值。'),
'cups':('遮挡与显露','两只杯子和方块共用深度缓冲。完整尺寸和位置由可见端点估计，隐藏期间横向运动跟随遮挡物，抬升时解除绑定。右下角单独显示方块以核对位置。相机和遮挡深度是估计值，边缘可能露出细小色条。'),
'shuffle':('洗牌 · 背景污染','SAM2 双向传播、光流对齐和局部材质过滤。使用已缓存的分割与深度、刚性夹爪和可见牌面。强反光仍可能误删真实边缘，部分帧夹持位置有偏差。'),
'0053':('书本','只重建当前片段中可见的书本。没有验证翻页或关节运动。'),
'0077':('毛巾遮挡饮料','非刚体可见表面。首轮误包含夹持工具，加入主体颜色与厚度过滤。夹持点附近有残留，饮料未单独建模。'),
'0086':('橡皮泥切割','Qwen 选择黄色目标，刚体近似无法表达切断与形变，未重建刀具。'),
'0090':('苹果摆动','首轮用可见轮廓拟合时发生缩放错误。Qwen 选择静态挡板与周期运动工具。新版保持尺度不变，遮挡轨迹为离线推断，挡板只重建正面。'),
'0101':('倾倒饮料','重叠候选被拒后，Qwen 重新选择瓶身。瓶子的纹理有偏色，没有重建液体流动。'),
'holdout':('铁盒 · 统一入口回归','使用原始图像目录运行 run.py。模型选择了单个铁盒。该片段无法证明算法能跟踪完整的开盖过程。')}
out={};items={};logs=[];vids=[];images=['changes.jpg','visibility.jpg','new.jpg']
for tag,(title,note) in desc.items():
 p=next(R.glob(tag+'*/movie.mp4'));d=p.parent;mm=np.array(read(d/'metrics.json'));cnt=0;cap=cv2.VideoCapture(str(p))
 while True:
  ok,img=cap.read()
  if not ok:break
  assert img.std()>5;cnt+=1
 cap.release();assert cnt==2*len(mm)
 name=tag+'.mp4';items[name]=p
 out[tag]=dict(title=title,scene=d.name,source_frames=len(mm),sha256=sha(p))
 if (d/'focus.json').exists() and read(d/'focus.json')['motion']=='RIGID':
  score=mm[mm[:,1]>0,2].mean()
  out[tag]['nonempty_mask_fit_iou']=float(score)
  note+=f' 非空掩码拟合 IoU 为 {score:.3f}。'
 for l in (d/'decisions.jsonl').read_text().splitlines():logs.append(dict(scene=tag,**json.loads(l)))
 vids.append(f'<section id="{tag}"><h2>{title}　<small>{len(mm)} 帧</small></h2><p>{note}</p><video controls playsinline preload="metadata" src="{name}"></video></section>')
print('decoded',sum(v['source_frames'] for v in out.values()),flush=True)
write(R/'validation.json',out);write(R/'agent.json',logs)
flip=read(R/'flicker.json');a,b=[r['single_frame_flips'] for r in flip]
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Agent4D | 跨场景测试</title><style>
body{max-width:1030px;margin:40px auto;padding:0 4%;background:#111b25;color:#edf3fa;font:16px/1.7 system-ui,sans-serif}p{color:#c6d4df}a,b{color:#9ae9be}img,video{width:100%;border-radius:6px;display:block}summary{cursor:pointer}section{margin:40px auto}small{font-size:15px;color:#9ae9be}nav a{display:inline-block;padding:5px 15px 5px 0}details{background:#192735;padding:16px;margin:16px 0}</style>
<b>AGENT4D　/　CV + NLP　 /　 MULTIMODAL LLM AGENT</b><h1>材料、遮挡与跨场景测试</h1>
<p>9 段离线诊断视频，共 955 个源帧，按 12 个源帧每秒播放。旧三组复用上轮资产，五个不同动作片段从 RGB 运行，铁盒另做统一入口回归。各片段范围有限。没有启动 L4GM 正式传播，也没有把未验收的场景标成成功。</p>
<nav>"""+''.join(f'<a href="#{k}">{v[0].split(" ·")[0]}</a>' for k,v in desc.items())+f"""</nav>
<h2>原片　/　上一版　/　本轮</h2><img src="changes.jpg">
<p>洗牌正视图缩放至 480×360，以最小颜色通道小于 218 作为前景。统计相邻三帧中仅中间帧翻转的像素，平均每帧 {a:.0f} → {b:.0f}，变化 {(b/a-1)*100:.1f}%。指标包含真实快速运动和压缩误差，不能直接当作背景误分率。</p>
<h2>方块何时消失和重现</h2><p>上下两组中，每组自上而下为原片、旧版、新版。F32 旧版直接消失，新版仍能看到方块。F159 开始逐步露出，与跟踪掩码仍有少量时差。</p><img src="visibility.jpg">
<h2>不同动作测试</h2><img src="new.jpg"><details><summary>模型与工具记录</summary><p>Qwen4-Max 共记录 {len(logs)} 次请求尝试，返回用量合计 {sum(x.get('usage',dict()).get('total_tokens',0) for x in logs)} tokens。包含重试。Qwen 选择参考帧、候选、刚体或可见表面，并根据反馈选择工具。开发期间调整了工具代码并重跑部分阶段，尚未完成冻结流程的跨数据集盲测。IoU 以参与拟合的 SAM2 非空掩码计算，无法衡量背面和全遮挡时的几何质量。</p><a href="agent.json">Qwen 决策</a>　<a href="validation.json">视频校验</a>　<a href="source.zip">代码与指标</a></details>"""+''.join(vids)+"""<script>document.querySelectorAll('video').forEach(v=>v.onplay=()=>document.querySelectorAll('video').forEach(w=>{if(v!=w)w.pause()}))</script></html>"""
(R/'index.html').write_text(page)
with zipfile.ZipFile(R/'source.zip','w',8) as z:
 for p in 'run.py acquire.py resolve.py feedback.py occlusion.py new_assets.py route.py workflow.py surfaces.py consensus.py policy.py fit_track.py r.cpp graph.py look.py assets.py draw.inc memorymovie.py amg.py tracker.py multi.py metric.py sample_new.py flicker.json'.split():z.write(R/p,p)
 for d in [p.parent for p in items.values()]:
  for p in d.glob('*.json'):
   if p.name not in ['seed.json','amg.json','input.json','tracks.json']:z.write(p,str(p.relative_to(R)))
with zipfile.ZipFile(R/'Agent4D_Common.zip','w',8) as z:
 for name,p in items.items():z.write(p,name)
 for name in ['index.html','validation.json','agent.json','source.zip']+images:z.write(R/name,name)
print(sha(R/'Agent4D_Common.zip'))