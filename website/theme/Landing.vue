<script setup>
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
const base = import.meta.env.BASE_URL
const { lang } = useData()
const t = (ja, en, ko) => ({ ja, en, ko })[lang.value]
const view = ref(0),
  person = ref(0),
  revision = ref(0),
  step = ref(0)
const names = ['Kaito', 'Hina', 'Sora']
const roles = computed(() =>
  t(['進行役', '調査', '技術検証'], ['Lead', 'Research', 'Testing'], ['진행', '조사', '기술 검증']),
)
const tabs = computed(() =>
  t(['会話', '組織図', '検証の経過'], ['Chat', 'Team', 'Checks'], ['대화', '조직도', '검증 과정']),
)
const chat = computed(() =>
  t(
    [
      '再送する前に、何を確かめる？ Hina は画面、Sora は動作を見てください。',
      '宛先と保存した本文を、送信前に表示しましょう。',
      '連打しても一度だけ届くか、テストします。',
      '確認画面は毎回出しますか？ ここだけ決めてください。',
    ],
    [
      'What should we check before resending? Hina, look at the screen. Sora, test the behavior.',
      'Show the recipient and saved text before sending.',
      'I’ll check that repeated clicks send only once.',
      'One decision for you. Should we always show the confirmation screen?',
    ],
    [
      '재전송 전에 무엇을 확인할까요? Hina는 화면을, Sora는 동작을 봐 주세요.',
      '전송 전에 수신자와 저장한 본문을 표시해요.',
      '여러 번 눌러도 한 번만 전송되는지 확인할게요.',
      '확인 화면을 매번 표시할까요? 이 부분만 결정해 주세요.',
    ],
  ),
)
const checks = computed(() =>
  t(
    [
      'レビューは仮承認。動作検証で修正が必要とわかり、ここで止めた。',
      '修正後の検証は合格。その後の変更で、再確認が必要になった。',
      '翌朝、最新版での合格を確認。開発責任者が取り込み可能と判断した。',
    ],
    [
      'Review was provisionally positive. Testing found a problem and stopped the change.',
      'The fix passed. A further change meant the team needed to test again.',
      'The latest revision passed the next morning. The lead cleared it for integration.',
    ],
    [
      '리뷰는 잠정 승인됐지만 동작 검증에서 수정이 필요해 중단했다.',
      '수정 후 통과했다. 이후 변경으로 다시 확인해야 했다.',
      '다음 날 아침 최신 버전이 통과해 개발 책임자가 병합할 수 있다고 판단했다.',
    ],
  ),
)
</script>
<template>
  <main class="home-aw">
    <section class="intro">
      <div>
        <small>ANIMAWORKS　/　FIELD GUIDE</small>
        <h1>
          {{ t('仕事を任せる。', 'Delegate a task.', '일을 맡기고,') }}<br /><em>{{
            t('チームで応える。', 'See a team respond.', '팀으로 답하다.')
          }}</em>
        </h1>
        <p>
          {{
            t(
              '一人に頼んだ仕事が、誰に渡り、どこで止まり、どう決まったか。記憶と役割を持つ AI チームの働き方を、3人のデモで試せます。',
              'Follow one request across an AI team with individual roles and memories. See who takes it, what stalls and how the team decides.',
              '각자 기억과 역할이 있는 AI 팀에 일을 맡겨 보세요. 누구에게 전달되고 어디에서 멈추고 어떻게 결정되는지 세 명의 데모로 따라갑니다.',
            )
          }}
        </p>
        <div class="actions">
          <a :href="base + lang + '/guides/first-team.html'"
            >{{ t('3人のチームを作る', 'Build your team', '세 명의 팀 만들기') }}　→</a
          >
          <a :href="base + lang + '/guidebook.html'">{{
            t('ガイド一覧', 'All guides', '전체 가이드')
          }}</a>
        </div>
      </div>
      <div class="cast">
        <figure v-for="n in [1, 0, 2]" :key="n">
          <img :src="base + names[n].toLowerCase() + '.png'" alt="" />
          <figcaption>{{ names[n] }}</figcaption>
        </figure>
      </div>
    </section>
    <section class="work">
      <div class="scene">
        <small>{{
          view === 2
            ? t('運用事例 · 匿名化', 'FIELD NOTES · ANONYMIZED', '익명화한 운영 사례')
            : t('架空のチーム · 操作例', 'FICTIONAL TEAM · DEMO', '가상 팀 · 예시')
        }}</small>
        <h2>
          {{
            view === 2
              ? t('なぜ、版Aで止めたのか。', 'Why stop at revision A?', '왜 A에서 멈췄을까요?')
              : t('一つの依頼、二つの視点。', 'One request, two perspectives.', '하나의 요청, 두 관점.')
          }}
        </h2>
        <div class="switches">
          <button v-for="(label, i) in tabs" :key="i" :aria-pressed="view === i" @click="view = i">
            {{ label }}
          </button>
        </div>
        <a :href="base + lang + '/case-studies/team.html'"
          >{{
            t(
              '8人が分担した実例を読む',
              'Read about eight roles in practice',
              '여덟 역할의 실제 사례 읽기',
            )
          }}
          →</a
        >
      </div>
      <div class="panel" aria-live="polite">
        <template v-if="view === 0">
          <div class="line" v-for="(message, i) in chat.slice(0, step + 1)" :key="i">
            <img :src="base + names[i % 3].toLowerCase() + '.png'" alt="" />
            <div>
              <strong>{{ names[i % 3] }}</strong>
              <p>{{ message }}</p>
            </div>
          </div>
          <button class="advance" @click="step = (step + 1) % 4">
            {{
              step === 3
                ? t('最初から', 'Replay', '처음부터')
                : t('次の発言', 'Next reply', '다음 대화')
            }}　{{ step + 1 }} / 4 →
          </button>
        </template>
        <template v-else-if="view === 1">
          <div class="tree">
            <button v-for="(name, i) in names" :key="i" :aria-pressed="person === i" @click="person = i">
              {{ name }} · {{ roles[i] }}
            </button>
          </div>
          <p>{{ names[person] }}　{{ chat[person] }}</p>
        </template>
        <template v-else>
          <div class="steps">
            <button
              v-for="(letter, i) in ['A', 'B', 'C']"
              :key="letter"
              :aria-pressed="revision === i"
              @click="revision = i"
            >
              {{ letter }}
            </button>
          </div>
          <p>{{ checks[revision] }}</p>
        </template>
      </div>
    </section>
    <details>
      <summary>
        {{ t('チームの動きを動画で見る', 'Watch the team in motion', '팀 동영상 보기') }}
      </summary>
      <img loading="lazy" :src="base + 'team-' + lang + '.webp'" :alt="tabs.join(' · ')" />
    </details>
  </main>
</template>
