"""YOLO 머리 모델을 어떻게 개선해 왔는지 정리한 PDF (발표 준비·팀원 공부용).

usage: python src/make_improve_report.py
결과: results/yolo_improvement_report.pdf (그림은 results/report_improve/)
수치는 CLAUDE.md 7절과 results/overnight/summary.json 등 실험 기록에서 옮긴 값 (이 스크립트는 다시 계산하지 않음).
"""
import pathlib as _pl, datetime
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
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT = _pl.Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "report_improve"; FIG.mkdir(parents=True, exist_ok=True)
PDF = ROOT / "results" / "yolo_improvement_report.pdf"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b0"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
pdfmetrics.registerFont(TTFont("Malgun", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunBd", "C:/Windows/Fonts/malgunbd.ttf"))
registerFontFamily("Malgun", normal="Malgun", bold="MalgunBd", italic="Malgun", boldItalic="MalgunBd")

# ---------- 실험 기록 (CLAUDE.md 7절) ----------
# 시연 영상 HT21-03 25~40초, '정밀도 90%로 맞춘 재현율' (헛박스 비율을 같게 맞춘 공정 비교)
PROGRESS = [("head_base\nCrowdHuman만", 54.7, "기준선"),
            ("head_ht21\n+HT21 영상", 68.0, "위에서 본 영상 추가"),
            ("head_site03\n+현장 75장", 71.5, "현장 적응"),
            ("n_site_all\n+현장 375장", 78.5, "현장 데이터 5배"),
            ("n_site_all_e40\n40 epoch", 80.2, "더 오래 학습"),
            ("s_site_all\nYOLO11s", 81.4, "모델 크기 n→s")]
# 잊어버림: (CrowdHuman 검증 재현율, 시연 영상 정밀도90% 재현율)
FORGET = [("head_base", 84.8, 54.7), ("head_ht21", 52.6, 68.0), ("n_site_all", 53.0, 78.5), ("n_site_mix", 82.7, 77.5)]


def fig_progress():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    xs = range(len(PROGRESS)); ys = [p[1] for p in PROGRESS]
    bars = ax.bar(xs, ys, width=0.62, color=[GRAY] + [ORANGE] * (len(ys) - 1), edgecolor="white", linewidth=2)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.2, f"{y:.1f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels([p[0] for p in PROGRESS], fontsize=7.5)
    ax.set_ylim(0, 95); ax.set_ylabel("정밀도 90%로 맞춘 재현율 (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); p = FIG / "progress.png"; fig.savefig(p, dpi=220); plt.close(fig); return p


def fig_forget():
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for name, ch, site in FORGET:
        c = GREEN if name == "n_site_mix" else (GRAY if name == "head_base" else ORANGE)
        ax.scatter(site, ch, s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(name, (site, ch), xytext=(6, 4 if name != "n_site_all" else -12), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("시연 영상 (정밀도 90% 재현율, %)"); ax.set_ylabel("눈높이 사진 CrowdHuman 재현율 (%)")
    ax.set_xlim(50, 85); ax.set_ylim(45, 92); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.text(51, 47, "← 현장만 학습하면 눈높이 실력을 잊음", fontsize=7.5, color=MUTED)
    fig.tight_layout(); p = FIG / "forget.png"; fig.savefig(p, dpi=220); plt.close(fig); return p


def fig_ignore():
    rows = [("② 회색 칠하기\n(지금 방식)", 40.8, 19.8, GRAY), ("① 라벨만 빼기", 46.4, 38.8, BLUE),
            ("③ 회색 +\n절반 규칙", 44.8, 20.7, BLUE), ("④ 손실에서 빼기\n(직접 구현)", 36.2, 17.3, GREEN)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, k, title in ((axs[0], 1, "빽빽한 사진 JHU (500명 이하) 인원 MAE"), (axs[1], 2, "시연 영상 HT21-03 인원 MAE")):
        vals = [r[k] for r in rows]
        ax.bar(range(4), vals, color=[r[3] for r in rows], width=0.6, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:.1f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in rows], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.tight_layout(); p = FIG / "ignore.png"; fig.savefig(p, dpi=220); plt.close(fig); return p


# ---------- PDF ----------
S = lambda **kw: ParagraphStyle("x", **{"fontName": "Malgun", "fontSize": 9.5, "leading": 14.5, "textColor": INK, **kw})
ST = {"title": S(fontName="MalgunBd", fontSize=19, leading=25, spaceAfter=4),
      "sub": S(fontSize=10, textColor=INK2, spaceAfter=10),
      "h1": S(fontName="MalgunBd", fontSize=13.5, leading=19, spaceBefore=10, spaceAfter=5),
      "h2": S(fontName="MalgunBd", fontSize=11, leading=16, spaceBefore=7, spaceAfter=3),
      "body": S(), "small": S(fontSize=8.3, leading=12, textColor=INK2),
      "bul": S(leftIndent=11, bulletIndent=2), "cell": S(fontSize=8.2, leading=11.5), "cellb": S(fontName="MalgunBd", fontSize=8.2, leading=11.5)}
P = lambda t, s="body": Paragraph(t, ST[s])
B = lambda t: Paragraph(t, ST["bul"], bulletText="•")


def table(rows, widths, hl=None):
    data = [[P(c, "cellb" if i == 0 else "cell") for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeede7")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#c3c2b7")), ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in (hl or []):
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdf0e6")))
    t.setStyle(TableStyle(st)); return t


def img(p, w):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize(); return Image(str(p), width=w, height=w * ih / iw)


def build():
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="CrowdFace YOLO 머리 모델 개선 과정", author="CrowdFace 팀")
    W = A4[0] - 36 * mm
    s = []
    s += [P("CrowdFace · YOLO 머리 모델 개선 과정", "title"),
          P(f"강남대학교 컴퓨터비전 미니프로젝트 · {datetime.date.today():%Y-%m-%d} · 전신 탐지(X) → 머리 탐지(Y) 모델을 어떻게 키웠는지", "sub")]

    s += [P("한눈에 보기", "h1"),
          B("시작점은 COCO 사전학습 YOLO11n(전신 '사람')을 <b>CrowdHuman 머리 박스로 다시 학습</b>한 head_base. 붐빌수록 전신은 못 세는데(61명+ 사진 21%) 머리는 79%를 셈."),
          B("시연 영상(시부야 교차로, 화면당 약 250명)에서 공정 비교 지표 <b>'정밀도 90%로 맞춘 재현율'이 54.7% → 81.4%</b>로 올라감."),
          B("효과가 컸던 것: <b>그 장면과 비슷한 데이터(+7%p)</b>, 모델 크기 n→s(+3%p), 무시 영역을 손실에서 빼기(빽빽한 사진 MAE -11%)."),
          B("효과가 없었던 것: P2 탐지층(작은 머리 그대로), 입력 1280, 전신+머리 결합, 섞은 데이터로 처음부터 재학습, YOLO26(같은 정밀도에서 +1%p)."),
          Spacer(1, 4), img(fig_progress(), W),
          P("그림 1. 시연 영상 HT21-03 25~40초(학습에 안 쓴 구간)에서 정밀도 90%로 맞춘 재현율. 회색 = 출발점.", "small")]

    s += [P("1. 성능을 어떻게 쟀나 (공정 비교 규칙)", "h1"),
          B("<b>재현율</b> = 정답 머리 중 박스로 찾은 비율, <b>정밀도</b> = 그린 박스 중 진짜 머리 비율. 예측 박스와 정답 박스를 IoU 0.3 이상, 1:1로 짝지음."),
          B("<b>MAE</b> = 사진(프레임)마다 |센 인원 - 정답 인원|의 평균 (np.abs(c - gt).mean()). 인원 세기가 목적이라 mAP(박스 위치)보다 중요하게 봄."),
          B("<b>신뢰도 기준은 검증 데이터에서 정하고 시험 데이터에서 잼.</b> 예: 시연 영상은 16~24초에서 기준을 정하고 25~40초로 시험."),
          B("<b>'찾은 비율'만 보면 속는다</b>: 기준을 낮추면 헛박스로도 오름. 그래서 모델마다 헛박스 비율이 같아지도록 <b>정밀도 90%에 맞춘 재현율</b>로 비교 (2026-11-23부터)."),
          B("<b>처음 보는 데이터</b>도 따로 확인: CrowdHuman 검증(눈높이 사진), JHU-CROWD++(초밀집 사진), HT21 다른 영상.")]

    s += [PageBreak(), P("2. 단계별로 바꾼 것과 결과", "h1")]
    rows = [["단계", "무엇을 바꿨나 (왜)", "결과", "배운 것"],
            ["① 머리 학습<br/>head_base", "COCO YOLO11n의 Detect 층을 80클래스 → 'head' 1클래스로 교체, backbone은 COCO 가중치 유지(전이학습). CrowdHuman 15,000장, 960, 30 epoch",
             "mAP50 0.812 · MAE 3.10. 붐빌수록 전신 21% vs 머리 79%", "가려진 몸 대신 머리를 세면 붐벼도 셀 수 있음"],
            ["② P2 탐지층<br/>head_p2", "작은 머리(30%가 16px 미만) 때문에 stride 4 탐지층을 yaml에 직접 추가 (Ultralytics에 YOLO11용 없음)",
             "mAP50 0.828로 올랐지만 16px 미만 재현율 48.7→48.4% 그대로, 느려짐", "층 추가로는 안 풀림 → 타일링(입력 확대)으로 +8.6%p: 원인은 해상도"],
            ["③ 신뢰도 기준", "Ultralytics 기본 0.25는 mAP용이라 덜 셈(87%). 검증에서 '센 합 = 정답 합'이 되는 값 찾기",
             "0.15 → MAE 3.10→2.28", "인원 세기엔 기준을 따로 맞춰야 함"],
            ["④ HT21 추가학습<br/>head_ht21", "시연 영상은 위에서 본 각도 → 같은 종류 영상 HT21-01·02·04로 20 epoch",
             "시연 정밀도90% 재현율 54.7→68.0%", "카메라 각도가 다르면 데이터도 그 각도가 필요"],
            ["⑤ 설정 조정·섞어 재학습", "입력 1280, NMS iou, CrowdHuman+HT21 섞어 다시 학습",
             "1280 +2%p뿐, 섞은 재학습은 오히려 나빠짐", "검증 90% vs 시험 66%: 장소 쏠림이 아니라 그 장면 모습(검은 외투·뒤통수)을 못 배운 것"],
            ["⑥ 현장 적응<br/>head_site03 → n_site_all", "시연 영상 0~15초 프레임으로 추가 학습 (16~24초 검증, 25~40초 시험)",
             "75장 71.5% → <b>375장 78.5%</b>", "<b>데이터 양이 가장 효과 큼 (+7%p)</b>"],
            ["⑦ 학습 길이·입력·모델 크기", "40 epoch / 입력 1280 / YOLO11s(파라미터 3.5배)",
             "80.2% / 72.0% / <b>81.4%</b>", "길이 +2%p, 1280 효과 없음(머리가 이미 큼), s +3%p"],
            ["⑧ 잊어버림 막기<br/>n_site_mix", "현장만 학습하면 눈높이 사진 재현율 85→53%로 잊음 → head_base에서 현장 + HT21 + CrowdHuman 2,000장 섞어 학습",
             "현장 77.5%(-1%p) · 눈높이 82.7% 회복 · MAE 6.8(가장 낮음)", "되풀이 학습(replay)으로 두 실력을 같이 유지 → 최종 후보"],
            ["⑨ YOLO26 비교", "더 새 모델이면 나은지: 같은 조건으로 CrowdHuman → HT21 → 현장",
             "같은 정밀도에서 +1%p, 현장 77.8%(11n 78.5%)", "처음 본 +10%p는 헛박스 덕이었음 → YOLO11 유지"],
            ["⑩ 무시 영역 처리", "CrowdHuman의 '무시 영역' 안 진짜 머리 처리 4가지를 10 epoch씩 같은 조건으로 비교",
             "④ 손실에서 빼기: JHU MAE 40.8→36.2, 시연 19.8→17.3. 30 epoch 본 학습(head_ign): JHU 재현율 53.4→61.0%, MAE 41.5→34.3, 처음 보는 장소 66.3→72.4%", "원본 사진은 살리고 잘못된 벌만 없애는 게 가장 좋음 → 기본 모델 후보"]]
    s += [table(rows, [W * .15, W * .37, W * .24, W * .24], hl=[6, 9, 10])]

    s += [PageBreak(), P("3. 잊어버림과 되풀이 학습", "h1"),
          P("시연 영상(위에서 본 영상)만 더 학습하면 그 장면은 잘하지만, 처음 학습한 눈높이 사진 실력을 잊는다(파국적 망각). "
            "head_base에서 다시 시작해 현장 프레임과 CrowdHuman 2,000장을 섞어 학습(n_site_mix)하자 두 실력을 함께 유지했다."),
          img(fig_forget(), W * 0.62),
          P("그림 2. 가로 = 시연 영상 실력, 세로 = 눈높이 사진 실력. 초록(n_site_mix)이 둘 다 높은 오른쪽 위.", "small")]

    s += [P("4. 무시 영역 처리: Ultralytics 손실 코드를 직접 고침", "h1"),
          P("CrowdHuman에는 너무 빽빽해 라벨을 못 단 '무시 영역'이 있다. 그 안에도 진짜 머리가 있어 그냥 두면 모델이 '머리인데 머리 아님'을 배운다. "
            "네 가지 처리 방법을 yolo11n에서 같은 조건(10 epoch, 960)으로 학습해 비교했다."),
          B("① 라벨만 빼기: 가장 단순. 빽빽한 사진에서 재현율 -6%p → 무시 영역의 머리를 배경으로 배운 탓."),
          B("② 회색으로 칠하기(지금 방식): 사진에서 지워 버림. ③ 절반 넘게 덮인 라벨까지 빼기는 빠진 라벨이 0.2%라 ②와 같음."),
          B("④ <b>손실에서 빼기</b>: 사진은 그대로 두고, 무시 영역을 클래스 1 박스로 적은 뒤 학습 때 그 안의 '배경' 앵커만 분류 손실(BCE)을 0으로. "
            "Ultralytics에 없는 기능이라 <font face='MalgunBd'>utils/loss.py v8DetectionLoss</font>의 손실 계산을 학습 중에만 바꿔 끼워 구현(overnight.py masked_loss)."),
          img(fig_ignore(), W),
          P("그림 3. 낮을수록 좋음. ④가 빽빽한 사진과 시연 영상 모두에서 가장 낮음. 눈높이 CrowdHuman은 네 방식이 비슷(MAE 2.3~2.6).", "small")]

    s += [P("5. 효과 정리", "h1")]
    rows = [["바꾼 것", "효과 (시연 영상 정밀도90% 재현율 등)", "판단"],
            ["그 장면과 비슷한 데이터 (HT21 → 현장 75 → 375장)", "+13.3%p → +3.5%p → +7.0%p", "<b>가장 효과 큼</b>"],
            ["모델 크기 YOLO11n → 11s", "+1~5%p (같은 조건)", "효과 있음, 속도 손해"],
            ["무시 영역 손실에서 빼기 (30 epoch)", "빽빽한 사진 재현율 +7.6%p, MAE -17%, 처음 보는 장소 +6%p", "<b>효과 있음</b>"],
            ["학습 길이 15 → 40 epoch", "+1.7~3%p", "조금"],
            ["되풀이 학습 (CrowdHuman 섞기)", "현장 -1%p, 눈높이 +30%p", "범용성에 필수"],
            ["타일링(입력 확대)", "작은 머리 +8.6%p (CrowdHuman), 시연 영상 효과 없음", "먼 카메라용"],
            ["P2 탐지층 / 입력 1280 / 전신+머리 결합 / YOLO26", "0 ~ +1%p", "효과 없음"]]
    s += [table(rows, [W * .42, W * .36, W * .22], hl=[1])]
    s += [P("6. 다음에 할 것", "h1"),
          B("④로 학습한 head_ign에서 현장 적응(ign_site_mix): 시연 정밀도90% 재현율 78.8%(n_site_mix 77.5%), JHU 재현율 57.8%(55.4%). 다음: YOLO11s + ④ + 현장 375장으로 최고(81.4%) 넘기."),
          B("현장 데이터의 효과가 가장 크므로, 실제 설치 때는 '그 카메라 영상 몇 분을 라벨링해 적응 + CrowdHuman 섞기'를 표준 절차로."),
          B("한계: 시연 영상 머리 탐지는 인원을 정답의 약 0.73배로 셈(검은 뒤통수) → 놓치면 위험을 낮게 봄. 초밀집(㎡당 4명 이상)은 밀도 지도(DM-Count)로 전환.")]

    def footer(c, d):
        c.saveState(); c.setFont("Malgun", 7.5); c.setFillColor(colors.HexColor(MUTED))
        c.drawString(18 * mm, 9 * mm, "CrowdFace · YOLO 머리 모델 개선 과정"); c.drawRightString(A4[0] - 18 * mm, 9 * mm, f"{d.page}")
        c.restoreState()
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("저장:", PDF)


if __name__ == "__main__":
    build()
