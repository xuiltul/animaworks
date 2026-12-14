const segmenter = new Intl.Segmenter('ja', { granularity: 'word' })
export default function tokenize(text) {
  return Array.from(segmenter.segment(text), (part) => (part.isWordLike ? part.segment : '')).filter(
    Boolean,
  )
}
