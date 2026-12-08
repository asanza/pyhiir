// pyhiir filter datasheet — Typst template.
// Data: JSON file named by sys.inputs.data (written by pyhiir.report.report_pdf);
// figures: SVG files next to it.  Layout only: every number comes from Python.

#let d = json(sys.inputs.at("data", default: "data.json"))

#let ink = rgb("#191919")
#let ink2 = rgb("#5f6368")
#let rule = rgb("#c9ccd1")
#let accent = rgb("#1d4f91")
#let stripe = rgb("#f4f6f9")
#let head-fill = rgb("#e6ebf2")
#let crit = rgb("#c62828")
#let crit-fill = rgb("#fdecea")

#set document(title: d.title + " — " + d.impl_label, author: "pyhiir " + d.version,
              keywords: ("pyhiir", "filter datasheet", d.marker))
#set text(font: "DejaVu Sans", size: 8.2pt, fill: ink, lang: "en")
#set par(leading: 0.52em, spacing: 0.9em)
#show raw: set text(font: "DejaVu Sans Mono")

#set page(
  paper: "a4",
  margin: (x: 1.7cm, top: 2.0cm, bottom: 1.9cm),
  header: context {
    if counter(page).get().first() > 1 {
      set text(7.2pt, fill: ink2)
      grid(columns: (1fr, auto),
        [#text(weight: "bold", fill: accent)[#d.title] #h(0.4em) #d.impl_label],
        [Filter datasheet])
      v(-0.35em)
      line(length: 100%, stroke: 0.4pt + rule)
    }
  },
  footer: context {
    set text(6.8pt, fill: ink2)
    line(length: 100%, stroke: 0.4pt + rule)
    v(-0.3em)
    grid(columns: (1fr, auto),
      [pyhiir #d.version #h(0.6em)·#h(0.6em) design hash #raw(d.hash) #h(0.6em)·#h(0.6em) #d.date],
      [Page #counter(page).display("1 of 1", both: true)])
  },
)

#show heading.where(level: 1): it => {
  v(0.9em)
  block(below: 0.5em, {
    set text(10.5pt, weight: "bold", fill: accent)
    it.body
    v(-0.55em)
    line(length: 100%, stroke: 0.7pt + accent)
  })
}
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.45em,
  text(8.8pt, weight: "bold", fill: ink, it.body))

// ── helpers ─────────────────────────────────────────────────────────────
#let small(body) = text(7.2pt, fill: ink2, body)

#let kv(pairs) = grid(columns: (auto, 1fr), column-gutter: 0.9em, row-gutter: 0.42em,
  ..pairs.map(p => (text(fill: ink2, p.at(0)), p.at(1))).flatten())

#let figure-block(f) = block(breakable: false, width: 100%, above: 0.8em, below: 0.9em, {
  text(7.8pt, weight: "bold", f.title)
  v(-0.2em)
  image(f.file, width: 100%)
  v(-0.35em)
  small(f.caption)
})

// Parameter | Ideal | Implemented | Unit | Conditions
#let param-table(rows) = {
  let cells = ()
  for (i, r) in rows.enumerate() {
    let bg = if r.crit { crit-fill } else if calc.odd(i) { stripe } else { none }
    let val = if r.crit { text(fill: crit, weight: "bold", r.impl) } else { text(weight: "bold", r.impl) }
    let name = if r.crit { text(fill: crit, weight: "bold", r.name) } else { r.name }
    cells += (
      table.cell(fill: bg, name),
      table.cell(fill: bg, align: right, text(fill: ink2, r.ideal)),
      table.cell(fill: bg, align: right, val),
      table.cell(fill: bg, text(fill: ink2, r.unit)),
      table.cell(fill: bg, text(7.2pt, fill: ink2, r.cond)),
    )
  }
  table(
    columns: (2.15fr, 0.8fr, 0.9fr, 0.55fr, 2.1fr),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt + ink2) } else { (bottom: 0.25pt + rule) },
    inset: (x: 4pt, y: 2.9pt),
    align: left + horizon,
    table.header(
      table.cell(fill: head-fill, text(weight: "bold")[Parameter]),
      table.cell(fill: head-fill, align: right, text(weight: "bold")[Ideal]),
      table.cell(fill: head-fill, align: right, text(weight: "bold")[Implemented]),
      table.cell(fill: head-fill, text(weight: "bold")[Unit]),
      table.cell(fill: head-fill, text(weight: "bold")[Conditions]),
    ),
    ..cells,
  )
}

// ── page 1: identity ────────────────────────────────────────────────────
#block(width: 100%, inset: (bottom: 0.2em), {
  text(7.5pt, weight: "bold", fill: accent, tracking: 0.12em)[FILTER DATASHEET]
  v(-0.2em)
  text(17pt, weight: "bold", d.title)
  v(-0.4em)
  text(9.5pt, fill: ink2, d.subtitle)
})
#line(length: 100%, stroke: 0.9pt + accent)

#grid(columns: (1fr, 1fr), column-gutter: 1.6em,
  [== Specification
   #kv(d.spec_rows)],
  [== Implementation
   #kv(d.impl_rows)])

#v(0.4em)
#if d.critical.len() > 0 {
  block(width: 100%, fill: crit-fill, stroke: (left: 3pt + crit), inset: 8pt, radius: 2pt, {
    text(9pt, weight: "bold", fill: crit)[Critical — not usable as implemented]
    for c in d.critical {
      v(0.15em)
      [#text(weight: "bold", fill: crit, c.title): #c.text]
    }
  })
} else {
  block(width: 100%, fill: stripe, stroke: (left: 3pt + rule), inset: 8pt, radius: 2pt, {
    text(weight: "bold")[No critical defect found.]
    h(0.4em)
    text(fill: ink2, d.critical_scope)
  })
}

== Key figures
#{
  let cells = ()
  for (i, r) in d.key_rows.enumerate() {
    let bg = if r.crit { crit-fill } else if calc.odd(i) { stripe } else { none }
    let val = if r.crit { text(fill: crit, weight: "bold", r.value) } else { text(weight: "bold", r.value) }
    cells += (table.cell(fill: bg, r.name), table.cell(fill: bg, align: right, val),
              table.cell(fill: bg, text(fill: ink2, r.unit)),
              table.cell(fill: bg, text(7.2pt, fill: ink2, r.cond)))
  }
  table(columns: (2.2fr, 0.9fr, 0.6fr, 2.3fr),
        stroke: (x, y) => (bottom: 0.25pt + rule), inset: (x: 4pt, y: 2.9pt),
        align: left + horizon, ..cells)
}

#for f in d.front_figures { figure-block(f) }

// ── sections ────────────────────────────────────────────────────────────
#for s in d.sections {
  [= #s.title]
  if s.intro != "" { small(s.intro); v(0.2em) }
  if s.rows.len() > 0 { param-table(s.rows) }
  if s.table.rows.len() > 0 {
    v(0.4em)
    let n = s.table.cols.len()
    table(
      columns: (auto,) * n,
      stroke: (x, y) => if y == 0 { (bottom: 0.6pt + ink2) } else { (bottom: 0.25pt + rule) },
      inset: (x: 3.5pt, y: 2.4pt), align: (x, y) => if x < 3 { left } else { right },
      table.header(..s.table.cols.map(c => table.cell(fill: head-fill, text(weight: "bold", c)))),
      ..s.table.rows.flatten().map(c => text(7pt, c)))
  }
  for f in s.figures { figure-block(f) }
}

// ── comparison ──────────────────────────────────────────────────────────
#if d.comparison.len() > 0 {
  [= Implementations compared]
  small(d.comparison_intro)
  v(0.2em)
  let hdr = d.comparison_cols
  let cells = ()
  for (i, r) in d.comparison.enumerate() {
    let bg = if r.current { head-fill } else if calc.odd(i) { stripe } else { none }
    for (j, c) in r.cells.enumerate() {
      cells.push(table.cell(fill: bg, align: if j == 0 { left } else { right },
        if r.current and j == 0 { text(weight: "bold", c) } else { c }))
    }
  }
  table(
    columns: (1fr,) + (auto,) * (hdr.len() - 1),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt + ink2) } else { (bottom: 0.25pt + rule) },
    inset: (x: 4pt, y: 2.9pt), align: horizon,
    table.header(..hdr.enumerate().map(((j, h)) => table.cell(fill: head-fill,
      align: if j == 0 { left + bottom } else { right + bottom },
      [#text(weight: "bold", h.at(0))#if h.at(1) != "" [ \ #text(7pt, fill: ink2, h.at(1))]]))),
    ..cells)
  for f in d.comparison_figures { figure-block(f) }
}

// ── advice ──────────────────────────────────────────────────────────────
#if d.notes.len() > 0 {
  [= Application notes]
  list(spacing: 0.6em, ..d.notes.map(n => [#n]))
}

// ── reading guide ───────────────────────────────────────────────────────
= How to read this datasheet
#small(d.reading_intro)
#v(0.3em)
#grid(columns: (30%, 1fr), column-gutter: 1em, row-gutter: 0.6em,
  ..d.glossary.map(g => (text(weight: "bold", g.at(0)), text(fill: ink, g.at(1)))).flatten())

== Method
#list(spacing: 0.5em, ..d.method.map(m => [#m]))

// ── C code ──────────────────────────────────────────────────────────────
#if d.code != "" {
  pagebreak()
  [= Generated C code (#raw(d.code_name))]
  small[The header as exported; its hash is the design hash in the footer.]
  v(0.3em)
  block(width: 100%, fill: stripe, inset: 6pt, radius: 2pt,
    text(6.1pt, raw(d.code, lang: "c")))
}

#pdf.attach(d.project_file, relationship: "source", mime-type: "application/json",
            description: "pyhiir design: File → Load design reads this PDF")
