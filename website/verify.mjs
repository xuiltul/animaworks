import fs from 'node:fs'
import path from 'node:path'
import assert from 'node:assert/strict'
import { languages, pages, route, repo, base, output, sourceRef } from './catalog.mjs'
import { launch } from './browser.mjs'

process.chdir(output)
const expected = new Set(['index.html', '404.html'])
for (const lang of languages) {
  expected.add(lang + '/index.html')
  for (const key of pages) {
    const file = lang + '/' + route(key) + '.html'
    expected.add(file)
    const html = fs.readFileSync(file, 'utf8')
    assert(html.includes(repo + '/edit/' + sourceRef + '/docs/ja/' + key + '.md'), file + ' edit link')
    assert(
      html.includes(repo + '/blob/' + sourceRef + '/docs/' + lang + '/' + key + '.md'),
      file + ' source link',
    )
  }
}
const files = fs.readdirSync('.', { recursive: true }).filter((file) => fs.statSync(file).isFile())
assert.deepEqual(new Set(files.filter((f) => f.endsWith('.html'))), expected)
const origin = 'http://localhost'
function localFile(url) {
  assert(url.pathname.startsWith(base), url.pathname)
  const name = decodeURIComponent(url.pathname.slice(base.length))
  const file = name.endsWith('/') || !name ? name + 'index.html' : name
  assert(files.includes(file), 'Missing ' + file)
  return path.resolve(file)
}
for (const file of expected) {
  const html = fs.readFileSync(file, 'utf8')
  for (const [, link] of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    const url = new URL(link, origin + base + file)
    if (url.origin === origin) localFile(url)
  }
}
const errors = []
const browser = await launch()
try {
  const page = await browser.newPage()
  page.setDefaultTimeout(6000)
  page.on('pageerror', (err) => errors.push(err.message))
  await page.route('**/*', async (request) => {
    const url = new URL(request.request().url())
    try {
      assert.equal(url.origin, origin)
      await request.fulfill({ path: localFile(url) })
    } catch (error) {
      errors.push(error.message)
      await request.abort()
    }
  })
  await page.goto(origin + base)
  await page.waitForURL(origin + base + 'ja/')
  for (const [i, lang] of languages.entries()) {
    await page.goto(origin + base + lang + '/', { waitUntil: 'networkidle' })
    await page.locator('.advance').click()
    assert.equal(await page.locator('.line').count(), 2)
    await page.locator('.switches button').nth(1).click()
    await page.locator('.tree button').last().click()
    assert.match(await page.locator('.panel p').innerText(), /Sora/)
    await page.locator('.switches button').nth(2).click()
    const initial = await page.locator('.panel p').innerText()
    await page.locator('.steps button').last().click()
    assert.notEqual(await page.locator('.panel p').innerText(), initial)
    await page.locator('summary').click()
    await page.locator('details img').evaluate((img) => img.decode())
    await page.locator('.DocSearch-Button').first().click()
    await page.locator('input[type=search]').first().fill(['待機', 'wait', '대기'][i])
    await page.locator('.result[href*="architecture/tasks"]').first().waitFor()
    await page.keyboard.press('Escape')
    await page.emulateMedia({ colorScheme: 'dark' })
    await page.setViewportSize({ width: 390, height: 844 })
    for (const suffix of ['', 'case-studies/team.html', 'reference/api.html']) {
      await page.goto(origin + base + lang + '/' + suffix, { waitUntil: 'networkidle' })
      assert(await page.evaluate(() => document.documentElement.classList.contains('dark')))
      assert(
        await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        lang + suffix,
      )
    }
    await page.setViewportSize({ width: 1280, height: 800 })
    await page.emulateMedia({ colorScheme: 'light' })
  }
  assert.deepEqual(errors, [])
  console.log(expected.size + ' HTML pages checked. All locales passed.')
} finally {
  await browser.close()
}
