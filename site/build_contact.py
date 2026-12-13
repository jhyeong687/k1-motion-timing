"""Generate the contact study chapter from the archived analyses and replays."""
from html import escape
import json
from pathlib import Path
import shutil
from recovery import results

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results/contact"
ASSETS=ROOT/"docs/assets"
R="rejoin_1500"
REPORT_NAME="Push-Detection-and-Motion-Recovery-on-K1.pdf"
REPORT_URL=REPORT_NAME


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def figure(name, alt, caption):
    return f'<figure class="paper-figure"><a href="assets/{name}.png"><img src="assets/{name}.png" loading="lazy" alt="{escape(alt)}"></a><figcaption>{caption}</figcaption></figure>'


def video_links(name):
    href = f"assets/{name}.mp4"
    return (f'<div class="video-links"><a href="{href}" target="_blank" rel="noopener">새 창에서 크게 보기</a>'
            f'<a href="{href}" download>MP4 다운로드</a></div>')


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
            f'{video_links(name)}</figcaption></figure>')
    return "".join(display)


def attitude_videos():
    archive = RESULTS/"attitude-replays.json"
    if not archive.is_file():
        return ""
    choices, display = [], []
    for index, (slug, row) in enumerate(json.loads(archive.read_text()).items()):
        left, right = (row["outcomes"][arm] for arm in ("fixed-advance", "combined"))
        assert left[R] != right[R] and row["variant"] == "nominal"
        title = "자세 보정을 더해 복귀한 장면" if right[R] else "자세 보정 후 복귀하지 못한 장면"
        details = f"{row['clip'].capitalize()} · 외란 {row['tick'] * .02:.2f}초 · {row['dose']:.2f} m/s"
        result = f"고정 앞당김 {'복귀' if left[R] else '미복귀'} · 자세 보정 추가 {'복귀' if right[R] else '미복귀'}"
        (ASSETS/(slug+".vtt")).write_text(f"WEBVTT\n\n00:00:00.000 --> 00:00:15.000\n{title}. {details}. {result}.\n")
        onset = row['tick'] * .02
        fall = (left if right[R] else right)["first_fall_s"]
        side = '왼쪽' if right[R] else '오른쪽'
        choices.append(f'<button type="button" aria-controls="{slug}" aria-pressed="{str(index == 0).lower()}">{onset:.2f}초에 밀기</button>')
        display.append(f'''<figure class="motion-case" id="{slug}" data-fall="{fall}">
          <div class="duel">
            <div class="duel-head"><span>40 ms 앞당김</span><span>앞당김 + 자세 보정</span></div>
            <div class="footage"><video controls muted playsinline preload="none"
              poster="assets/{slug}-poster.jpg" aria-label="{details}. 왼쪽은 앞당김, 오른쪽은 자세 보정 추가">
              <source src="assets/{slug}.mp4" type="video/mp4">
              <track kind="captions" srclang="ko" label="한국어" src="assets/{slug}.vtt">
            </video></div>
            <div class="transport" hidden>
              <button type="button" data-toggle>재생</button>
              <input type="range" min="0" max="1" step="0.01" value="0" aria-label="외란 후 경과 시간">
              <span class="clock">0.00 s</span>
              <select aria-label="재생 속도"><option value=".25">0.25×</option><option value=".5">0.5×</option><option selected value="1">1×</option></select>
              <button type="button" data-expand aria-label="전체 화면">⛶</button>
            </div>
          </div>
          <figcaption>
            <div class="moments" hidden>
              <button type="button" data-time="0">외란 시작</button>
              <button type="button" data-time="{fall}">{side} 낙상 · {fall:.3f}초</button>
              <button type="button" data-time="1.5">복귀 판정 · 1.50초</button>
            </div>
            <p><b>Dance1 · {onset:.2f}초에 밀었을 때</b> {side} K1이 외란을 받은 지 {fall:.3f}초 뒤에 넘어졌다. {'자세를 보정한 오른쪽만' if right[R] else '동작만 앞당긴 왼쪽만'} 1.5초 시점에 원래 동작을 따라갔다.</p>
            <p class="note">외란 지속 시간 100 ms · 충격량 ÷ 질량 {row["dose"]:.2f} m/s · 영상 25 fps. 시점 버튼은 해당 시각 이후 첫 프레임을 표시한다.</p>
            {video_links(slug)}
          </figcaption>
        </figure>''')
    return f'''<div class="motion-switch" aria-label="Dance1 외란 시점" role="group" hidden>{''.join(choices)}</div>
        {''.join(display)}'''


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
        change_action = alert["attitude_only_vs_advance_by_pulse"]["240"]
        short = alert["attitude_only_vs_keep_short"][R]
        sham = alert["shams"]["phase-temporal-combined"]
        alarms = (f'<h4>센서 경보 시점에 적용했을 때</h4><p>240 ms 외란 {p["n"]:,}건에서 같은 경보에 자세 보정을 추가한 '
                  f'복귀율 차이는 {effect(same_alarm)}였다. 보정 동작을 고정하고 경보만 바꾼 차이는 {effect(same_action)}였다. '
                  f'무외란 {sham["n"]}건에서는 새 검출기가 {sham["alarms"]}번 보정을 실행했고 낙상은 {sham["falls"]}건이었다.</p>'
                  f'<p>부차 비교에서는 새 검출기가 자세 보정만 실행했을 때 유지 대비 복귀율이 {effect(attitude_only[R])}, '
                  f'전체 낙상률이 {effect(attitude_only["full_fall"])} 변했다.</p>' +
                  f'<p>저장된 같은 경보 재실행을 다시 비교했다. 앞당김을 자세 보정 단독으로 바꾸자 240 ms 외란에서 '
                  f'복귀율은 {effect(change_action[R])}, 전체 낙상률은 {effect(change_action["full_fall"])} 변했다. '
                  f'120 ms 외란에서 자세 보정 단독과 유지의 복귀율 차이는 {effect(short)}였다.</p>' +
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
<p class="note">MuJoCo 상태를 직접 읽는 시험이다. 한 조건에서 480 ms까지 모든 후보를 계산한 실제 계산 시간은 중앙값 {latency:.1f} ms,
90백분위수 {slow:.1f} ms였다. 시뮬레이션에서 적용한 80 ms 개입 시각에는 계산 시간이 추가되지 않았다.</p>
{figure('contact-shadow','예측 지평별 복귀율 변화와 고정 동작별 낙상·복귀율','왼쪽은 예측 길이에 따른 복귀율 변화와 95% 구간. 오른쪽은 주 비교인 320 ms 예측과 각 고정 동작의 결과다.')}
</div>'''


def build():
    source=RESULTS/"summary.json"
    report=ROOT/"docs"/REPORT_NAME
    if not source.is_file() or not (RESULTS/"replays.json").is_file():
        return ""
    result=json.loads(source.read_text())
    required = {"attitude-verification", "development", "landmark", "jitter", "g1-transfer", "sensor", "alert",
                "alert-verification", "coupling", "attitude-alert", "pose-timing"}
    if not required <= result.keys() or not report.is_file():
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
    action = result["attitude-alert"]["attitude_only_vs_advance_by_pulse"]["240"][R]
    headline = figure("contact-summary", "240 ms 외란에서 검출기별 경보 수와 제어 방식별 복귀율 변화",
        "같은 240 ms 외란 720건을 비교했다. 오른쪽 첫 줄은 개입을 고정한 검출기 비교, 둘째 줄은 경보를 고정한 개입 비교다. 가로선은 95% 구간이다.")
    nominal = result["attitude-verification"]["variants"]["nominal"]
    pose = result["pose-timing"]
    return f"""
<section id="contact-study" class="chapter followup contact-study" aria-labelledby="contact-heading">
  <header>
    <p class="stamp">01 &nbsp; / &nbsp; DETECTION</p>
    <h2 id="contact-heading">경보가 울린 뒤, K1은 동작을 되찾았을까?</h2>
    <p>춤을 추거나 스쿼트를 하는 중에는 몸을 기울이는 일이 자연스럽다. 정상적인 기울임과 외부에서 밀린 움직임을 구별하기 위해 동작 구간마다 센서 오차를 다르게 해석하는 검출기를 구현했다. K1의 공개 동작 추종 정책은 다시 학습하지 않고 그대로 사용했다.</p>
  </header>
  <div class="protocol">
    <div><h3>무엇을 바꿨나</h3><p>기준 검출기는 센서값이 목표에서 크게 벗어난 상태가 두 번 이어지면 경보를 울린다. 새 검출기는 동작 구간마다 평소 오차의 범위를 구해 두고, 그 범위를 얼마나 벗어나는지 두 시간 척도로 누적한다.</p></div>
    <div><h3>무엇을 고정했나</h3><p>같은 자세와 제어 이력을 복원해 같은 힘으로 밀었다. 두 검출기 모두 첫 경보가 울리면 K1이 40 ms 뒤의 자세를 먼저 따라가도록 했다. 경보가 없으면 원래 동작을 유지했다.</p></div>
  </div>
  {results(result)}
  <p class="note">외란 시작 후 120 ms 이내에 첫 경보가 울리고 그때까지 넘어지지 않아야 감지로 셌다. 복귀하려면 1.5초까지 넘어지지 않고 마지막 0.2초 동안 관절 각도 오차(RMS) 0.20 rad 이하, 몸통 방향 오차 15° 이하를 유지해야 한다.</p>
  <details class="fold"><summary>센서 신호와 오경보, 신뢰구간 산출 방법</summary>
    <p>Dance1, Dance2, Squat의 공개 추종 정책을 그대로 사용했다. 몸통 각속도와 중력 방향, 관절 각도와 속도를 참조 동작과 비교했다. 두 검출기의 경보 기준은 밀지 않은 별도 실행 120건에서 각각 정했다. 검증용 무외란 180건에서 기준 검출기는 0건, 구간별 검출기는 1건의 오경보를 냈다.</p>
    <p>각 외란 길이에서 동작 3개 × 장면 60개 × 세기 4단계를 비교했다. 같은 동작과 장면의 결과를 함께 재표집해 두 비율 차이의 95% 신뢰구간을 구했다. %p는 두 백분율의 차이다.</p>
    {update}
    {detector_figure}
    {headline}
  </details>
  <div id="featured-replays" class="study-part">
    <p class="stamp">02 &nbsp; / &nbsp; MOTION RECOVERY</p>
    <h2>몸통 자세까지 보정하면 어떻게 될까?</h2>
    <p>이번에는 검출기 없이 밀기 시작한 지 60&nbsp;ms 뒤에 대응을 결정했다. 왼쪽은 동작을 40&nbsp;ms 앞당겼다. 오른쪽은 여기에 몸통 기울기와 각속도에 따라 최대 4°의 자세 보정을 더했다.</p>
    <p class="note">결과가 엇갈린 두 장면을 골랐다. 각 영상의 좌우는 시작 상태와 외란이 같다. 두 영상은 시작 자세와 물리 조건이 다르다.</p>
    {attitude_videos()}
  </div>
  <div id="interpretation" class="study-part">
    <p class="stamp">03 &nbsp; / &nbsp; FINDINGS</p>
    <h2>자세 보정의 효과는 장면에 따라 달랐다</h2>
    <div class="interpret-grid">
      <div><h3>사전에 정한 검증</h3>
        <p>기본 조건 {nominal['n']:,}건에서 동작을 앞당기고 자세까지 보정한 경우 {nominal['counts']['combined'][R]}건이 복귀했다. 앞당김만 적용한 경우보다 {signed(nominal['paired']['fixed-advance'][R]['pp'])}%p, 원래 동작을 유지한 경우보다 {signed(nominal['paired']['keep'][R]['pp'])}%p 높았다. 두 차이 모두 미리 정한 개선 폭(각각 2%p와 3%p)에 못 미쳤다.</p></div>
      <div><h3>같은 경보 기록을 다시 비교한 결과</h3>
        <p>240 ms 외란에서 구간별 검출기를 그대로 두고, 동작을 앞당기는 대신 몸통 자세만 보정하자 복귀율 차이는 {effect(action)}였다. 기존 자료를 다시 분석해 얻은 결과라서 새로운 장면에서도 효과가 이어지는지 확인해야 한다.</p></div>
    </div>
    <p class="conclusion">이번 실험에서 감지율이 올라도 복귀율이 함께 오르지는 않았다. 다음 질문은 경보가 울린 순간의 발 접촉 상태와 몸통 기울기로 어떤 대응이 유리한지 구별할 수 있느냐는 것이다. 실물 K1에서는 아직 검증하지 않았다.</p>
  </div>
  <details class="fold"><summary>자세 보정 검증과 낙상률 상세 결과</summary>{attitude_section(result)}</details>
  <details class="fold"><summary>다섯 가지 대응을 미리 시뮬레이션한 결과</summary>{shadow_section(result)}</details>
  <details class="fold" id="timing-study"><summary>착지 전후의 타이밍, 물리 조건과 G1 결과</summary>
  <p>K1의 착지와 발 떼기 부근 {dev['n']:,}조건에서 참조 동작의 시각을 바꿨다. 지연과 물리 설정 모두에서 성공해야 한다는 조건 아래, 사후에 고른 개입의 복귀 여지는 최선의 고정 개입 대비 {effect(state)}였다. G1 6개 동작에서는 고정 앞당김과 유지가 모두 {g1['arms']['60:40'][R]}/{g1['n']:,}조건에서 복귀했다. G1은 시뮬레이터에서 제공한 외란 시각을 사용했다.</p>
  {figure("contact-atlas","K1 외란 시각별 타이밍 효과와 G1 6개 모션의 앞당김 효과","왼쪽은 K1에서 결정 시각과 시계 이동량을 교차한 결과. 오른쪽은 G1에서 고정 앞당김을 검증한 결과다. 구간은 물리 장면을 기준으로 재표집했다.")}
  <h3>앞당김으로 결과가 바뀐 두 실행</h3>
  <div class="contact-replay-grid">{videos()}</div>
  <p class="note">두 영상은 전체 K1 개발 실행에서 고른 예시다. 앞당기기가 어떤 조건에서는 복귀를 만들고, 다른 조건에서는 복귀를 없앴다.</p>
  {figure("contact-landmark","착지 기준점을 보호한 시계 변형과 비교 곡선","같은 크기와 길이의 두 변형으로 예정 착지 기준점을 보호하거나 이동시켰다. 1.5초 복귀 차이는 "+signed(mechanism['pp'])+"%p였고, 실제 착지 횟수 차이는 작았다.")}
  {figure("contact-robustness","지연과 물리 변화 아래의 복귀 가능성 및 충격량별 검출 결과","여러 조건에서 모두 복귀한 행동만 성공으로 셌다. 합성 센서 잡음에서 1.3 m/s 외란을 120 ms 안에 발견한 건 100 ms 펄스 "+str(by_width[100])+"/60건, 220 ms 펄스 "+str(by_width[220])+"/60건이었다.")}
  <p class="note">센서 합성 잡음에서 무외란 오경보 {noise['alarms']}/{noise['n']}건, 단측 95% 상한 {100*noise['upper95']:.2f}%.</p>
  <p>관절과 몸통 상태를 기준 모션에 맞춰 위상을 고르는 별도 실험도 수행했다. {pose['n']:,}조건의 1.5초 복귀는 기준 유지 {pose['arms']['keep'][R]}건, 고정 앞당김 {pose['arms']['fixed'][R]}건, 자세 직접 비교 {pose['arms']['pose-0'][R]}건, 속도 외삽을 포함한 비교 {pose['arms']['pose-3'][R]}건이었다.</p>
  </details>
  <details class="fold" id="contact-data"><summary>실험 보고서와 실행별 기록</summary>
  <ul class="downloads"><li><a href="{REPORT_URL}" download="{REPORT_NAME}">외란 검출과 동작 복귀 실험 보고서 <span>PDF</span></a></li><li><a href="Contact-Timing-Under-Pushes.pdf" download>이전 착지·타이밍 보고서 <span>PDF</span></a></li>{assets}</ul></details>
</section>
"""


if __name__=="__main__":
    print(build())
