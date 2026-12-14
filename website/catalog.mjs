// Explicit publication list. Paths are relative to docs/<locale>.
export const languages = ['ja', 'en', 'ko']
export const groups = [
  [
    ['はじめに', 'Start here', '시작하기'],
    'README overview vision guides/first-team guides/handoffs guides/routine-work',
  ],
  [
    ['組織と設計', 'Teams and design', '조직과 설계'],
    'case-studies/team concepts/decisions brain-mapping',
  ],
  [
    ['仕組み', 'Architecture', '아키텍처'],
    'architecture/index architecture/anima-files architecture/process architecture/execution architecture/prompt architecture/lifecycle architecture/messaging architecture/tasks',
  ],
  [
    ['記憶', 'Memory', '기억'],
    'memory/index memory/priming memory/retrieval memory/activity-log memory/consolidation',
  ],
  [
    ['外部連携', 'Integrations', '외부 연동'],
    'integrations/index integrations/slack integrations/hub integrations/zoom integrations/meetings',
  ],
  [
    ['運用と安全', 'Operations and safety', '운영과 보안'],
    'operations/index operations/recovery security enclave operations/configuration operations/dev-team operations/company operations/gpu operations/slim-runtime-migration',
  ],
  [
    ['リファレンス', 'Reference', '참조'],
    'reference/README reference/cli reference/tool-cli reference/config reference/api reference/modules',
  ],
].map(([labels, paths]) => [labels, paths.split(' ')])
export const pages = groups.flatMap(([, paths]) => paths)
export const route = (path) => (path === 'README' ? 'guidebook' : path.replace(/\/README$/, '/index'))
export const repo = 'https://github.com/xuiltul/animaworks'

// The local preview and the GitHub Pages project live at different roots.
export const base = process.env.DOCS_PAGES === '1' ? '/animaworks/' : '/'
export const output = base === '/' ? 'dist' : 'pages-dist'
export const sourceRef = process.env.VITE_DOCS_REF || 'main'
