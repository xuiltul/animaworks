import fs from 'node:fs'
import path from 'node:path'
import { languages, groups, pages, route, repo, sourceRef } from './catalog.mjs'
import { launch } from './browser.mjs'

const put = (file, body) => {
  fs.mkdirSync(path.dirname('content/' + file), { recursive: true })
  fs.writeFileSync('content/' + file, body)
}
function read(file) {
  if (fs.realpathSync('../' + file) !== path.resolve('..', file)) throw Error(file)
  return fs.readFileSync('../' + file)
}
const outside = new Set(['demo/README.md', 'demo/README.ja.md', 'deploy/meeting/README.md'])
function links(text, lang, key) {
  return text.replace(/\]\(([^)\s]+\.md)(#[^)]*)?\)/g, (_, url, anchor = '') => {
    const target = path.join('docs', lang, path.dirname(key), url)
    if (outside.has(target)) {
      read(target)
      return '](' + repo + '/blob/' + sourceRef + '/' + target + anchor + ')'
    }
    const rel = path.relative('docs/' + lang, target).slice(0, -3)
    if (!pages.includes(rel)) throw Error(key + ' -> ' + url)
    return '](/' + lang + '/' + route(rel) + '.md' + anchor + ')'
  })
}
fs.rmSync('content', { force: true, recursive: true })
const browser = await launch()
const diagrams = new Map()
const sections = {}
try {
  const tab = await browser.newPage()
  await tab.route('**/*', (route) => route.abort())
  await tab.addScriptTag({ path: 'node_modules/mermaid/dist/mermaid.min.js' })
  await tab.evaluate(() =>
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: 'base',
      themeVariables: {
        primaryColor: '#e1f6f1',
        primaryBorderColor: '#268575',
        primaryTextColor: '#15394a',
        lineColor: '#496879',
      },
      flowchart: { htmlLabels: false },
    }),
  )
  for (const [i, lang] of languages.entries()) {
    const titles = {}
    for (const key of pages) {
      const source = 'docs/' + lang + '/' + key + '.md'
      let body = links(
        read(source)
          .toString()
          .replace(/^<!--.*-->\n/gm, '')
          .trim(),
        lang,
        key,
      )
      const title = body.match(/^# (.+)$/m)?.[1]
      if (!title) throw Error(source)
      titles[key] = title
      for (const [match, code] of body.matchAll(/^```mermaid\n([\s\S]*?)^```/gm)) {
        if (!diagrams.has(code)) {
          const id = 'diagram' + diagrams.size
          const svg = await tab.evaluate(
            async ([id, code]) => (await mermaid.render(id, code)).svg,
            [id, code],
          )
          put('public/diagrams/' + id + '.svg', svg)
          diagrams.set(code, id)
        }
        const url = '/diagrams/' + diagrams.get(code) + '.svg'
        const label = body
          .split(match)[0]
          .match(/^#+ (.+)$/gm)
          .at(-1)
          .replace(/^#+ /, '')
        body = body.replace(match, '[![' + label + '](' + url + ')](' + url + ')')
      }
      put(
        lang + '/' + route(key) + '.md',
        '---\ntitle: ' +
          JSON.stringify(title) +
          '\nsourceRef: ' +
          JSON.stringify(sourceRef) +
          '\nsource: ' +
          source +
          '\n---\n\n' +
          body +
          '\n',
      )
    }
    sections[lang] = groups.map(([labels, keys], j) => ({
      text: labels[i],
      collapsed: j > 1,
      items: keys.map((k) => ({ text: titles[k], link: '/' + lang + '/' + route(k) })),
    }))
    put(lang + '/index.md', '---\nlayout: page\nsidebar: false\ntitle: AnimaWorks\n---\n\n<Landing />\n')
    put('public/team-' + lang + '.webp', read('docs/images/team-' + lang + '.webp'))
  }
} finally {
  await browser.close()
}
for (const name of ['kaito', 'hina', 'sora']) {
  put('public/' + name + '.png', read('demo/presets/ja-anime/assets/' + name + '/avatar_bustup.png'))
}
put(
  'index.md',
  '---\nlayout: page\nhead:\n  - - meta\n    - http-equiv: refresh\n      content: "0; url=./ja/"\n---\n\n[日本語](/ja/) · [English](/en/) · [한국어](/ko/)\n',
)
put('public/.nojekyll', '')
put('.vitepress/sections.json', JSON.stringify(sections))
put('.vitepress/config.mjs', fs.readFileSync('config.mjs'))
fs.cpSync('theme', 'content/.vitepress/theme', { recursive: true })
console.log(pages.length + ' articles × 3, ' + diagrams.size + ' diagrams')
