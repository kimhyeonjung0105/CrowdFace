"""군중 영상 약 20개 영상별 인원 세기 정확도 PDF (video_bench.py 결과로 만듦).

usage: python src/video_bench.py eval → python src/make_video_report.py
결과: results/video_accuracy_report.pdf (그림은 results/report_video/)
"""
import json, pathlib as _pl, datetime
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
import sys
ROOT = _pl.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cvio import imread, imwrite

SUM = json.loads((ROOT / "results/video_bench/summary.json").read_text(encoding="utf-8"))
FIG = ROOT / "results/report_video"; FIG.mkdir(parents=True, exist_ok=True)
PDF = ROOT / "results/video_accuracy_report.pdf"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
KEYS = ["body", "head_base", "n_site_mix", "dm"]
COL = {"body": "#2a78d6", "head_base": "#eb6834", "n_site_mix": "#1baf7a", "dm": "#8a4fd3"}
NAME = {"body": "전신 YOLO (기존 X)", "head_base": "머리 head_base", "n_site_mix": "머리 n_site_mix", "dm": "밀도 지도 DM-Count"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 8.5,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
pdfmetrics.registerFont(TTFont("Malgun", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunBd", "C:/Windows/Fonts/malgunbd.ttf"))
registerFontFamily("Malgun", normal="Malgun", bold="MalgunBd", italic="Malgun", boldItalic="MalgunBd")

ORDER = sorted(SUM, key=lambda k: SUM[k]["ref_mean"])          # 사람 적은 영상 → 많은 영상
GT = [k for k in ORDER if SUM[k]["ref"] == "정답"]
NOGT = [k for k in ORDER if SUM[k]["ref"] != "정답"]


def fig_ratio(names, title, fname, ref_label):
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(names) + 1.1))
    ys = np.arange(len(names))
    for j, k in enumerate(KEYS):
        xs = [SUM[n]["models"].get(k, {}).get("ratio") for n in names]
        pts = [(x * 100, y) for x, y in zip(xs, ys) if x is not None]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] + (j - 1.5) * 0.12 for p in pts], s=26, color=COL[k], label=NAME[k],
                       edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(100, color=INK2, lw=1, ls="--"); ax.text(101, len(names) - 0.4, f"= {ref_label}", fontsize=7.5, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([f"{n}  ({SUM[n]['ref_mean']:.0f}명)" for n in names], fontsize=7.8)
    ax.set_xlabel(f"센 인원 ÷ {ref_label} (%)"); ax.set_xlim(0, max(160, ax.get_xlim()[1]))
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.18 if len(names) > 6 else -0.3))
    fig.tight_layout(); p = FIG / fname; fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig); return p


def fig_crowd():
    """사람 수가 많을수록 어떻게 되나: x = 정답 평균 인원, y = 센 비율"""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for k in KEYS:
        pts = [(SUM[n]["ref_mean"], SUM[n]["models"][k]["ratio"] * 100) for n in GT if k in SUM[n]["models"]]
        if pts:
            pts.sort(); ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COL[k], ms=4, lw=1.4, label=NAME[k])
    ax.axhline(100, color=INK2, lw=1, ls="--"); ax.set_xscale("log")
    ax.set_xlabel("영상의 평균 정답 인원 (명, 로그 눈금)"); ax.set_ylabel("센 인원 ÷ 정답 (%)")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout(); p = FIG / "crowd.png"; fig.savefig(p, dpi=220); plt.close(fig); return p


def thumbs():
    """영상마다 첫 프레임 작은 사진 (어떤 장면인지)"""
    names = ORDER; tiles = []
    for n in names:
        src = SUM[n]["src"]; base = {"HT21": "data/ht21/HT21", "MOT20": "data/mot20/MOT20", "MOT16": "data/mot16/MOT16"}[src]
        d = next((ROOT / base / sp / n for sp in ("train", "test") if (ROOT / base / sp / n).exists()), None)
        im = imread(str(sorted((d / "img1").glob("*.jpg"))[0])) if d else np.zeros((270, 480, 3), np.uint8)
        t = cv2.resize(im, (320, 180)); cv2.rectangle(t, (0, 0), (320, 24), (17, 30, 50), -1)
        cv2.putText(t, n, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
    while len(tiles) % 4: tiles.append(np.full((180, 320, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    p = FIG / "thumbs.jpg"; imwrite(str(p), sheet); return p


S = lambda **kw: ParagraphStyle("x", **{"fontName": "Malgun", "fontSize": 9.3, "leading": 14, "textColor": INK, **kw})
ST = {"title": S(fontName="MalgunBd", fontSize=19, leading=25, spaceAfter=4), "sub": S(fontSize=10, textColor=INK2, spaceAfter=10),
      "h1": S(fontName="MalgunBd", fontSize=13.5, leading=19, spaceBefore=10, spaceAfter=5),
      "body": S(), "small": S(fontSize=8, leading=11.5, textColor=INK2), "bul": S(leftIndent=11, bulletIndent=2),
      "cell": S(fontSize=7.3, leading=9.6), "cellb": S(fontName="MalgunBd", fontSize=7.3, leading=9.6)}
P = lambda t, s="body": Paragraph(t, ST[s])
B = lambda t: Paragraph(t, ST["bul"], bulletText="•")


def img(p, w):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize(); return Image(str(p), width=w, height=w * ih / iw)


def table(rows, widths):
    data = [[P(c, "cellb" if i == 0 else "cell") for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeede7")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#c3c2b7")), ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def cell(r, k):
    v = r["models"].get(k)
    if not v: return "-"
    s = f"{v['ratio']:.0%} · {v['MAE']:.0f}"
    if "recall" in v: s += f"<br/>재현 {v['recall']:.0%} 정밀 {v['precision']:.0%}"
    if v.get("seen"): s += "<br/><font color='#898781'>(학습에 씀)</font>"
    return s


def best(r):
    ks = [k for k in ("head_base", "n_site_mix", "dm") if k in r["models"] and not r["models"][k].get("seen")]
    return min(ks, key=lambda k: r["models"][k]["MAE"]) if ks else None


def mean_over(names, k, f):
    v = [SUM[n]["models"][k][f] for n in names if k in SUM[n]["models"] and not SUM[n]["models"][k].get("seen")]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def build():
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                            title="CrowdFace 영상별 인원 세기 정확도", author="CrowdFace 팀")
    W = A4[0] - 32 * mm; s = []
    s += [P("CrowdFace · 군중 영상 {}개 인원 세기 정확도".format(len(SUM)), "title"),
          P(f"{datetime.date.today():%Y-%m-%d} · HT21·MOT20·MOT16 (모두 비상업 연구용 공개 데이터) · 전신 YOLO vs 우리 머리 YOLO vs 밀도 지도", "sub")]
    # 요약
    s += [P("한눈에 보기", "h1")]
    for k in KEYS:
        m, n = mean_over(GT, k, "ratio"); e, _ = mean_over(GT, k, "MAE")
        if m is not None:
            s.append(B(f"<b>{NAME[k]}</b>: 정답 있는 영상 {n}개 평균 센 비율 {m:.0%}, 프레임당 인원 오차(MAE) {e:.1f}명"))
    wins = {}
    for n in GT:
        b = best(SUM[n]); wins[b] = wins.get(b, 0) + 1
    s.append(B("영상마다 오차가 가장 작은 방법(학습에 쓴 영상 제외): " + ", ".join(f"{NAME[k]} {v}개" for k, v in sorted(wins.items(), key=lambda x: -x[1]) if k)))
    s += [Spacer(1, 4), img(thumbs(), W), P("그림 1. 영상 첫 장면 (사람 적은 것 → 많은 것 순서).", "small")]

    s += [P("어떻게 쟀나", "h1"),
          B("<b>센 비율</b> = 센 인원 합 ÷ 정답 인원 합 (100%면 딱 맞게 셈, 낮으면 놓침, 높으면 헛것). <b>MAE</b> = 프레임마다 |센 인원 - 정답 인원|의 평균."),
          B("영상마다 고르게 최대 200프레임. 신뢰도 기준은 각 모델을 만든 곳에서 정한 값 그대로(head_base 0.15, n_site_mix 0.17, 전신 0.25) → '새 장소에 그냥 설치'한 상황."),
          B("HT21 정답은 머리 박스 → 박스 위치까지 맞힌 <b>재현율·정밀도</b>(IoU 0.3 이상 1:1)도 표시. MOT20·MOT16 정답은 <b>전신 박스</b>(가려진 사람 포함)라 인원만 비교."),
          B("정답이 없는 영상(HT21 test, MOT20 test)은 밀도 지도 DM-Count 인원을 기준으로 삼은 <b>참고값</b> (DM-Count는 HT21-03에서 정답의 106%)."),
          B("n_site_mix는 HT21-01~04로 학습했으므로 그 영상 결과는 '(학습에 씀)'으로 표시하고 평균에서 뺌."),
          B("HT21은 MOT20 일부 장면을 머리 박스로 다시 라벨링한 데이터라 같은 영상이 겹침(HT21-01 = MOT20-01, HT21-11 = MOT20-07, HT21-15 = MOT20-06, "
            "첫 프레임 화소 차이 0으로 확인) → 겹친 MOT20 3개는 빼고 MOT16 영상으로 채움.")]

    s += [PageBreak(), P("정답 있는 영상", "h1"), img(fig_ratio(GT, "센 인원 ÷ 정답 (점선 = 딱 맞음)", "ratio_gt.png", "정답"), W), P("그림 2. 영상별 센 비율 (위로 갈수록 사람 많음). 점선 오른쪽 = 더 셈, 왼쪽 = 놓침.", "small")]
    rows = [["영상", "정답 평균 / 최대", "전신 YOLO", "머리 head_base", "머리 n_site_mix", "DM-Count"]]
    for n in GT:
        r = SUM[n]
        rows.append([f"<b>{n}</b><br/>{r['src']} · {'머리' if r['gt_kind'] == 'head' else '전신'} 정답", f"{r['ref_mean']:.0f} / {r['ref_max']:.0f}명"] + [cell(r, k) for k in KEYS])
    s += [Spacer(1, 6), P("표 1. 각 칸 = 센 비율 · MAE(명). 머리 정답 영상은 재현율·정밀도도.", "small"),
          table(rows, [W * .17, W * .12, W * .17, W * .19, W * .19, W * .16])]
    s += [Spacer(1, 6), img(fig_crowd(), W), P("그림 3. 사람이 많은 영상일수록 각 방법의 센 비율. 전신은 붐빌수록 크게 떨어짐.", "small")]

    if NOGT:
        s += [PageBreak(), P("정답 없는 영상 (DM-Count 기준 참고값)", "h1"),
              img(fig_ratio(NOGT, "센 인원 ÷ DM-Count (참고)", "ratio_nogt.png", "DM-Count"), W)]
        rows = [["영상", "DM-Count 평균 / 최대", "전신 YOLO", "머리 head_base", "머리 n_site_mix"]]
        for n in NOGT:
            r = SUM[n]
            rows.append([f"<b>{n}</b><br/>{r['src']}", f"{r['ref_mean']:.0f} / {r['ref_max']:.0f}명"] + [cell(r, k) for k in KEYS[:3]])
        s += [Spacer(1, 6), table(rows, [W * .2, W * .17, W * .21, W * .21, W * .21])]

    s += [P("해석", "h1")] + [B(t) for t in interpret()]

    def footer(c, d):
        c.saveState(); c.setFont("Malgun", 7.5); c.setFillColor(colors.HexColor(MUTED))
        c.drawString(16 * mm, 8 * mm, "CrowdFace · 영상별 인원 세기 정확도"); c.drawRightString(A4[0] - 16 * mm, 8 * mm, f"{d.page}"); c.restoreState()
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("저장:", PDF)


def interpret():
    out = []
    body = [SUM[n]["models"]["body"]["ratio"] for n in GT]
    hb = [SUM[n]["models"]["head_base"]["ratio"] for n in GT]
    big = [n for n in GT if SUM[n]["ref_mean"] >= 100]
    if big:
        out.append(f"사람이 평균 100명 이상인 영상 {len(big)}개에서 전신 YOLO는 평균 {np.mean([SUM[n]['models']['body']['ratio'] for n in big]):.0%}, "
                   f"머리 head_base는 {np.mean([SUM[n]['models']['head_base']['ratio'] for n in big]):.0%}, DM-Count는 "
                   f"{np.mean([SUM[n]['models']['dm']['ratio'] for n in big]):.0%}를 셈.")
    out.append(f"전신 YOLO 센 비율 범위 {min(body):.0%}~{max(body):.0%}, 머리 head_base {min(hb):.0%}~{max(hb):.0%}.")
    mot = [n for n in GT if SUM[n]["src"] != "HT21"]
    if mot:
        out.append("MOT20·MOT16 정답은 가려진 사람까지 센 전신 박스라, 머리가 완전히 가려진 사람도 정답에 들어감 → 머리 탐지가 100%보다 낮게 나오는 것이 자연스러움.")
    out.append("현장 적응 모델(n_site_mix)은 학습에 쓴 HT21 영상에서만 비교가 불공정하므로 회색 표시. 처음 보는 MOT 영상에서의 값이 실제 일반화 성능.")
    return out


if __name__ == "__main__":
    build()
