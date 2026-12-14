import DefaultTheme from 'vitepress/theme'
import { useData } from 'vitepress'
import { h } from 'vue'
import Landing from './Landing.vue'
import tokenize from './tokenize'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app, siteData }) {
    app.component('Landing', Landing)
    // Functions are omitted from serialized site data. Use the same tokenizer at query time.
    siteData.value.themeConfig.search.options.miniSearch.options.tokenize = tokenize
  },
  Layout() {
    const { frontmatter } = useData()
    return h(DefaultTheme.Layout, null, {
      'doc-before': () =>
        frontmatter.value.source &&
        h(
          'a',
          {
            class: 'source',
            href:
              'https://github.com/xuiltul/animaworks/blob/' +
              frontmatter.value.sourceRef +
              '/' +
              frontmatter.value.source,
          },
          frontmatter.value.source,
        ),
    })
  },
}
