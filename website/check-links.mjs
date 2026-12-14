import fs from 'node:fs'
import path from 'node:path'
import MarkdownIt from 'markdown-it'
import { languages, pages } from './catalog.mjs'
const md = new MarkdownIt()
const files = [
  'README.md',
  'README_ja.md',
  'README_ko.md',
  'README_zh.md',
  'demo/README.md',
  'demo/README.ja.md',
  'docs/README.md',
  ...languages.flatMap((lang) => pages.map((key) => 'docs/' + lang + '/' + key + '.md')),
]
for (const file of files) {
  const text = fs.readFileSync('../' + file, 'utf8')
  for (const token of md.parse(text, {})) {
    if (token.type === 'fence' && !text.split('\n')[token.map[1] - 1].trim().startsWith(token.markup))
      throw Error(file + ' unclosed fence')
    for (const child of token.children ?? []) {
      const url = child.attrGet('href') || child.attrGet('src')
      if (!url || /^(https?:|mailto:|#)/.test(url)) continue
      const target = path.resolve('..', path.dirname(file), decodeURIComponent(url.split('#')[0]))
      if (!target.startsWith(path.resolve('..') + path.sep) || !fs.existsSync(target))
        throw Error(file + ' -> ' + url)
    }
  }
}
console.log(files.length + ' Markdown files checked')
