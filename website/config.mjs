import { defineConfig } from 'vitepress'
import fs from 'node:fs'
import path from 'node:path'
import sections from './sections.json'
import { languages, repo, base, output } from '../../catalog.mjs'
import tokenize from './theme/tokenize.js'

const version = fs.readFileSync('../pyproject.toml', 'utf8').match(/^version = "([^"]+)"/m)[1]
const locales = {}
const search = {}
for (const [i, lang] of languages.entries()) {
  const t = (...words) => words[i]
  const label = t('日本語', 'English', '한국어')
  const sidebar = sections[lang]
  locales[lang] = {
    label,
    lang,
    themeConfig: {
      sidebar,
      nav: [
        { text: t('ガイド', 'Guide', '가이드'), link: '/' + lang + '/guidebook' },
        { text: t('事例', 'Cases', '사례'), link: '/' + lang + '/case-studies/team' },
        { text: 'v' + version, link: repo },
      ],
      editLink: {
        pattern: ({ frontmatter }) =>
          'https://github.com/xuiltul/animaworks/edit/' +
          frontmatter.sourceRef +
          '/' +
          frontmatter.source.replace('docs/' + frontmatter.source.split('/')[1] + '/', 'docs/ja/'),
        text: t('GitHub で編集', 'Edit Japanese source', '일본어 원문 편집'),
      },
      outline: { label: t('このページ', 'On this page', '이 페이지') },
      docFooter: { prev: t('前へ', 'Previous', '이전'), next: t('次へ', 'Next', '다음') },
      sidebarMenuLabel: t('目次', 'Menu', '목차'),
      returnToTopLabel: t('上へ', 'Back to top', '맨 위로'),
    },
  }
  const buttonText = t('検索', 'Search', '검색')
  search[lang] = {
    translations: {
      button: { buttonText, buttonAriaLabel: buttonText },
      modal: {
        noResultsText: t('一致する記事はありません', 'No results for', '검색 결과 없음'),
        resetButtonTitle: t('クリア', 'Clear', '지우기'),
        footer: {
          selectText: t('選択', 'Select', '선택'),
          navigateText: t('移動', 'Navigate', '이동'),
          closeText: t('閉じる', 'Close', '닫기'),
        },
      },
    },
  }
}
export default defineConfig({
  title: 'AnimaWorks',
  locales,
  base,
  outDir: path.resolve(output),
  appearance: true,
  themeConfig: {
    search: { provider: 'local', options: { locales: search, miniSearch: { options: { tokenize } } } },
  },
  markdown: {
    config(md) {
      // Render documentation as text. Only the generated landing page embeds Vue.
      md.set({ html: false })
      const render = md.renderer.rules.text
      md.renderer.rules.text = (...args) => render(...args).replaceAll('{{', '&#123;&#123;')
      md.core.ruler.after('inline', 'landing', (state) => {
        if (state.src.trim() === '<Landing />') {
          const component = new state.Token('html_block', '', 0)
          component.content = '<Landing />'
          state.tokens = [component]
        }
      })
    },
  },
})
