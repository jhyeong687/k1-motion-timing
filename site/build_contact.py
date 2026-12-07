"""Generate the contact study chapter from the archived analyses and replays."""
from html import escape
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results/contact"
ASSETS=ROOT/"docs/assets"
R="rejoin_1500"
REPORT_NAME="Contact-Timing-Under-Pushes.pdf"
REPORT_URL=REPORT_NAME+"?v=attitude-final"


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def figure(name, alt, caption):
    return f'<figure class="paper-figure"><a href="assets/{name}.png"><img src="assets/{name}.png" loading="lazy" alt="{escape(alt)}"></a><figcaption>{caption}</figcaption></figure>'


def videos():
    items=json.loads((RESULTS/"replays.json").read_text())
    display=[]
    for name,row in items.items():
        win=name.endswith("saved")
        title="앞당김으로 복귀한 실행" if win else "앞당김으로 복귀를 놓친 실행"
        before,after=(row["outcomes"][k] for k in ("0:0","60:40"))
        def text(result):
            if result["rejoin_1500"]:
                return "1.5초 시점 복귀"
            if result["full_fall"]:
                return f"+{result['first_fall_s']:.2f}초 낙상"
            return "1.5초 시점 미복귀"
        summary=f"{row['clip'].capitalize()} · 외란 {row['onset_s']:.2f}초 · {row['dose']:.2f} m/s"
        note=f"원래 박자 {text(before)} · +40 ms 앞당김 {text(after)}"
        captions=(f"WEBVTT\n\n00:00:00.000 --> 00:00:06.000\n{title}. "
                  f"{summary}. {note}.\n")
        (ASSETS/(name+".vtt")).write_text(captions)
        display.append(f'<figure class="contact-video"><video controls muted playsinline preload="none"'
            f' poster="assets/{name}-poster.jpg" aria-label="{title}"><source src="assets/{name}.mp4" type="video/mp4">'
            f'<track kind="captions" srclang="ko" label="한국어" src="assets/{name}.vtt"></video>'
            f'<figcaption><b>{title}</b><span>{summary}</span><span>{note}</span>'
            f'<a href="assets/{name}.mp4" download>영상 다운로드</a></figcaption></figure>')
    return "".join(display)


def attitude_videos():
    archive = RESULTS/"attitude-replays.json"
    if not archive.is_file():
        return ""
    display = []
    for slug, row in json.loads(archive.read_text()).items():
        title = "자세 보정을 더해 복귀한 장면" if slug.endswith("-rejoined") else "자세 보정 후 복귀하지 못한 장면"
        details = f"{row['clip'].capitalize()} · 외란 {row['tick'] * .02:.2f}초 · {row['dose']:.2f} m/s"
        advance, combined = (row["outcomes"][arm][R] for arm in ("fixed-advance", "combined"))
        result = f"고정 앞당김 {'복귀' if advance else '미복귀'} · 자세 보정 추가 {'복귀' if combined else '미복귀'}"
        (ASSETS/(slug+".vtt")).write_text(f"WEBVTT\n\n00:00:00.000 --> 00:00:15.000\n{title}. {details}. {result}.\n")
        display.append(f'<figure class="contact-video"><video controls muted playsinline preload="none" '
                       f'poster="assets/{slug}-poster.jpg" aria-label="{title}"><source src="assets/{slug}.mp4" type="video/mp4">'
                       f'<track kind="captions" srclang="ko" label="한국어" src="assets/{slug}.vtt"></video>'
                       f'<figcaption><b>{title}</b><span>{details}</span><span>{result}</span>'
                       f'<a href="assets/{slug}.mp4" download>영상 다운로드</a></figcaption></figure>')
    return ('<div class="contact-replay-grid">'+"".join(display)+'</div>'
            '<p class="note">독립 검증에서 고정 앞당김과 자세 보정의 1.5초 판정이 서로 다른 예시를 한 쌍씩 재현했다.</p>')


def effect(item):
    return f"{signed(item['pp'])}%p (95% 구간 {signed(item['ci'][0])}~{signed(item['ci'][1])}%p)"


def attitude_section(result):
    if "attitude-verification" not in result:
        return ""
    check = result["attitude-verification"]
    nominal = check["variants"]["nominal"]
    vs_keep = nominal["paired"]["keep"]
    vs_advance = nominal["paired"]["fixed-advance"]
    secondary = nominal["attitude_only_vs_keep"]
    verdict = "사전에 정한 복귀·낙상 기준을 통과했다." if check["passes"] else "사전에 정한 복귀·낙상 기준에 미달했다."
    fixed_plot = figure("contact-attitude-verification", "기준 자세 보정의 복귀율과 클립 종료까지의 낙상률 변화",
                        "왼쪽은 1.5초 복귀율 변화, 오른쪽은 클립 종료까지의 낙상률 변화. 작은 수직선은 낙상률 변화의 단측 95% 상한이다.")
    alarms = ""
    if "attitude-alert" in result:
        alert = result["attitude-alert"]
        p = alert["primary"]
        same_alarm = p["paired"]["phase-temporal-advance"][R]
        same_action = p["paired"]["raw-recalibrated-combined"][R]
        attitude_only = alert["attitude_only_vs_keep_long"]
        sham = alert["shams"]["phase-temporal-combined"]
        alarms = (f'<h4>센서 경보 시점에 적용했을 때</h4><p>240 ms 외란 {p["n"]:,}건에서 같은 경보에 자세 보정을 추가한 '
                  f'복귀율 차이는 {effect(same_alarm)}였다. 보정 동작을 고정하고 경보만 바꾼 차이는 {effect(same_action)}였다. '
                  f'무외란 {sham["n"]}건에서는 새 검출기가 {sham["alarms"]}번 보정을 실행했고 낙상은 {sham["falls"]}건이었다.</p>'
                  f'<p>부차 비교에서는 새 검출기가 자세 보정만 실행했을 때 유지 대비 복귀율이 {effect(attitude_only[R])}, '
                  f'전체 낙상률이 {effect(attitude_only["full_fall"])} 변했다.</p>' +
                  figure("contact-attitude-alert", "느린 외란에서 센서 경보와 자세 보정을 조합한 비교",
                         "이전에 독립 검증한 검출기 자료를 새 보정 동작으로 다시 실행했다. 경보가 없었던 경우도 분모에 포함했다."))
    return f'''<div id="attitude-study">
<h3>박자와 함께 몸통 자세를 보정하면</h3>
<p>센서로 읽은 몸통 기울기와 각속도로 목표 자세를 최대 4° 보정했다. 새 장면·외란 {check["manifest"]["scenarios"]:,}조건에서 기본 설정, 20 ms 추가 지연, 120 ms 외란을 비교했다.</p>
<p>기본 설정에서 1.5초 복귀율은 유지 대비 {effect(vs_keep[R])}, 40 ms 고정 앞당김 대비 {effect(vs_advance[R])}였다.
고정 앞당김 대비 전체 낙상률 변화의 단측 95% 상한은 {signed(vs_advance["full_fall"]["one_sided_upper95"])}%p였다. {verdict}</p>
<p>부차 비교군인 자세 보정 단독은 기본 설정에서 유지 대비 복귀율 {effect(secondary[R])},
전체 낙상률 {effect(secondary['full_fall'])}였다. 본 검증의 주 평가 대상은 앞당김과 자세 보정을 합친 동작이었다.</p>
{fixed_plot}
{attitude_videos()}
{alarms}
</div>'''


def shadow_section(result):
    if "shadow" not in result:
        return ""
    study = result["shadow"]
    primary = study["primary"]
    names = {"keep": "기준 유지", "advance": "40 ms 앞당김", "delay": "40 ms 지연",
             "attitude": "4° 자세 보정", "combined": "앞당김과 자세 보정"}
    best = study["best_fixed_descriptive"]
    latency, slow = study["forecast_wall_ms"]
    return f'''<div id="shadow-study">
<h3>짧은 예측으로 개입을 골랐을 때</h3>
<p>외란 시작 80 ms 뒤의 MuJoCo 상태에서 다섯 동작을 시험했다. 마찰이 다른 두 예측 모델에 남은 외란을 알려주지 않고,
두 모델 중 더 나쁜 결과를 기준으로 동작을 골랐다. 320 ms 예측의 복귀율은 {primary['n']:,}조건에서 유지 대비
{effect(primary['paired']['keep'][R])}, 같은 자료에서 성적이 가장 높았던 고정 동작인
{names[best]} 대비 {effect(primary['paired'][best][R])}였다.</p>
<p class="note">MuJoCo 상태를 직접 읽는 시험이다. 한 조건에서 480 ms까지 모든 후보를 계산한 벽시계 시간은 중앙값 {latency:.1f} ms,
90백분위수 {slow:.1f} ms였다. 시뮬레이션에서 적용한 80 ms 개입 시각에는 계산 시간이 추가되지 않았다.</p>
{figure('contact-shadow','예측 지평별 복귀율 변화와 고정 동작별 낙상·복귀율','왼쪽은 예측 길이에 따른 복귀율 변화와 95% 구간. 오른쪽은 주 비교인 320 ms 예측과 각 고정 동작의 결과다.')}
</div>'''


def build():
    source=RESULTS/"summary.json"
    report=ROOT/"docs"/REPORT_NAME
    if not source.is_file() or not (RESULTS/"replays.json").is_file():
        return ""
    result=json.loads(source.read_text())
    if not {"development","landmark","jitter","g1-transfer","sensor","alert","alert-verification"}<=result.keys() or not report.is_file():
        return ""
    dev=result["development"]["aggregate"]
    g1=result["g1-transfer"]["aggregate"]
    mechanism=result["landmark"]["protected_vs_later_notch"][R]
    jitter=result["jitter"]["headroom"]
    state=jitter["joint"]["headroom"]
    noise=result["sensor"]["shams"]["synthetic"]
    spectrum=result["sensor"]["readiness_grid"]
    by_width={x["pulse_ms"]:x["detected_in_time"] for x in spectrum if x["noise"]=="synthetic" and x["dose"]==1.3}
    stage_files=("development","landmark","jitter","g1-transfer","sensor","alert")
    if "alert-verification" in result:
        stage_files+=("alert-verification",)
    raw_names = {"development":"K1 타이밍 지도","landmark":"착지 기준점 실험","jitter":"시각·물리 민감도",
                 "g1-transfer":"G1 실행 기록","sensor":"센서 검출 시험",
                 "alert":"검출기 개발 평가","alert-verification":"검출기 독립 확인"}
    if "coupling" in result:
        stage_files+=("coupling",)
        raw_names["coupling"]="검출과 타이밍 결합"
    if "pose-timing" in result:
        stage_files+=("pose-timing",)
        raw_names["pose-timing"]="자세 기반 위상 선택"
    if "attitude-verification" in result:
        stage_files+=("attitude", "attitude-verification")
        raw_names.update({"attitude":"몸통 자세 보정 파일럿", "attitude-verification":"몸통 자세 보정 독립 검증"})
    if "attitude-alert" in result:
        stage_files+=("attitude-alert", "attitude-alert-sham")
        raw_names.update({"attitude-alert":"센서 경보와 자세 보정", "attitude-alert-sham":"자세 보정 무외란 재실행"})
    if "shadow" in result:
        stage_files+=("shadow",)
        raw_names["shadow"]="짧은 예측으로 개입 선택"
    files=[]
    for stage in stage_files:
        sourcefile=RESULTS/(stage+".jsonl.gz")
        destination=ASSETS/("contact-"+sourcefile.name)
        shutil.copyfile(sourcefile,destination)
        files.append(f'<li><a href="assets/{destination.name}" download>{raw_names[stage]} <span>JSONL.GZ</span></a></li>')
    assets="".join(files)
    alert=result["alert"]
    old,new=alert["shams"]["old"],alert["shams"]["phase-temporal"]
    update=(f"<p>정상 모션의 위상별 센서 오차를 기준으로 삼고, 두 시간 길이에서 오차를 누적한 검출기를 별도로 평가했다. "
            f"120 ms 안에 유효한 경보를 낸 외란은 기존 {alert['timely']['old']}/{alert['pushes']}건, "
            f"새 검출기 {alert['timely']['phase-temporal']}/{alert['pushes']}건이었다. "
            f"무외란은 오경보 {old['alarms']}/{old['n']}건과 {new['alarms']}/{new['n']}건이었다.</p>")
    if "alert-verification" in result:
        verify=result["alert-verification"]
        primary=verify["by_pulse_ms"]["240"]
        counts=primary["counts"]
        changes=primary["phase_vs"]["raw-recalibrated"]
        sham=verify["shams"]["phase-temporal"]
        update+=(f"<p>새 시드와 240 ms 외란의 독립 확인에서도, 같은 방식으로 오경보를 보정한 기준법 "
                 f"{counts['raw-recalibrated']}/{primary['n']}건과 새 검출기 {counts['phase-temporal']}/{primary['n']}건을 비교했다. "
                 f"차이는 {signed(changes['pp'])}%p (95% 구간 {signed(changes['ci'][0])}~{signed(changes['ci'][1])}%p)였고, "
                 f"새 검출기의 오경보는 {sham['alarms']}/{sham['n']}건이었다.</p>")
    if "coupling" in result:
        coupled=result["coupling"]["240"]
        old=coupled["counts"]["raw-recalibrated"][R]
        new=coupled["counts"]["phase-temporal"][R]
        paired=coupled["phase_vs"]["raw-recalibrated"][R]
        update+=(f"<p>두 검출기가 각각 경보를 낸 시점에 같은 +40 ms 앞당김을 적용했다. "
                 f"240 ms 외란 {coupled['n']}건의 1.5초 복귀는 새 검출기 {new}건, 기준 검출기 {old}건이었다. "
                 f"복귀 차이는 {signed(paired['pp'])}%p (95% 구간 {signed(paired['ci'][0])}~{signed(paired['ci'][1])}%p)였다.</p>")
    detector_figure=figure("contact-detector","별도 장면에서 세 검출기와 오경보 비교",
        "검출기마다 같은 무외란 자료에서 기준을 맞춘 결과다. 오른쪽 막대 끝은 오경보율의 단측 95% 상한이다.")
    return f"""
<section id="contact-study" class="chapter followup contact-study" aria-labelledby="contact-heading">
  <header>
    <p class="stamp">CONTACT TIMING / K1 &amp; UNITREE G1</p>
    <h2 id="contact-heading">착지 앞뒤로 박자를 바꾸면<br>원래 동작으로 돌아올까?</h2>
    <p>Dance1·Dance2의 착지와 발 떼기 구간을 중심으로 같은 상태에서 타이밍을 바꿨다. 이어 명령 시각, 물리 설정, 별도의 G1 추종기에서도 회복 여지가 남는지 확인했다.</p>
  </header>
  <div class="contact-key">
    <div><strong>{dev['n']:,}조건</strong><span>K1 타이밍 지도</span></div>
    <div><strong>{signed(state['pp'])}%p</strong><span>지연·물리 변화에 모두 견딘 사후 개선 여지</span></div>
    <div><strong>{g1['arms']['60:40'][R]}/{g1['n']:,}</strong><span>G1 +40 ms의 1.5초 복귀 · 유지 {g1['arms']['0:0'][R]}건</span></div>
  </div>
  {figure("contact-atlas","K1 외란 시각별 타이밍 효과와 G1 6개 모션의 앞당김 효과","왼쪽은 K1에서 결정 시각과 시계 이동량을 교차한 결과. 오른쪽은 G1에서 고정 앞당김을 검증한 결과다. 구간은 물리 장면을 기준으로 재표집했다.")}
  <h3>같은 외란에서 방향이 갈린 두 실행</h3>
  <div class="contact-replay-grid">{videos()}</div>
  <p class="note">두 영상은 전체 K1 개발 실행에서 고른 예시다. 앞당기기가 어떤 조건에서는 복귀를 만들고, 다른 조건에서는 복귀를 없앴다.</p>
  {figure("contact-landmark","착지 기준점을 보호한 시계 변형과 비교 곡선","같은 크기와 길이의 두 변형으로 예정 착지 기준점을 보호하거나 이동시켰다. 1.5초 복귀 차이는 "+signed(mechanism['pp'])+"%p였고, 실제 착지 횟수 차이는 작았다.")}
  {figure("contact-robustness","지연과 물리 변화 아래의 복귀 가능성 및 충격량별 검출 결과","여러 조건에서 모두 복귀한 행동만 성공으로 셌다. 합성 센서 잡음에서 1.3 m/s 외란을 120 ms 안에 발견한 건 100 ms 펄스 "+str(by_width[100])+"/60건, 220 ms 펄스 "+str(by_width[220])+"/60건이었다.")}
  <p class="note">센서 합성 잡음에서 무외란 오경보 {noise['alarms']}/{noise['n']}건, 단측 95% 상한 {100*noise['upper95']:.2f}%. 실험은 모두 MuJoCo에서 수행했다. G1은 시뮬레이터에서 제공한 외란 시각을 사용했다.</p>
  <h3>밀리는 속도까지 바꿔 검출기를 시험했다</h3>
  {update}
  {detector_figure}
  {attitude_section(result)}
  {shadow_section(result)}
  <details class="fold"><summary>실험 보고서와 실행별 기록</summary>
  <ul class="downloads"><li><a href="{REPORT_URL}" download="{REPORT_NAME}">접촉 전환과 타이밍 실험 보고서 <span>PDF</span></a></li>{assets}</ul></details>
</section>
"""


if __name__=="__main__":
    print(build())
