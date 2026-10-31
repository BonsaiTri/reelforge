# Example: "Csgo is dumb" — part 1

Reference outputs produced by ReelForge from a ~25-minute CS:GO commentary
clip. The EDLs are the canonical fixtures used for validation and
regression checks; they exercise both pipeline modes:

| File | Mode | Contents |
|------|------|----------|
| `Csgo is dumb p1.edl.json` | short-form (gaming) | 7 clips, hook + title + rationale |
| `Csgo is dumb p1.longform.edl.json` | longform | 12 sections, chapters, retained pacing |

Both EDLs carry a `source` block, which is why they can be rendered
against a different copy of the source media:

```
reelforge render "Csgo is dumb p1.edl.json" -o out.mp4 --source your-source.mp4
```

The rendered previews (`*.preview.mp4`) are large generated artifacts and
are **not** committed under normal Git. They live here only as local
reference files; regenerate them with the command above. If you need the
historical previews in a shared repository, put them under Git LFS or
another intentional large-file storage strategy — do not commit plain MP4
blobs.

## Schema snapshot

- `source`: `{path, duration, fps, width, height}` — identifies the media
  the EDL was cut from.
- `clips`: ordered list of `{start, end, score, text, why}` — each cut's
  source in/out times, its ranking score, and the transcript excerpt and
  rationale the director recorded.
- `mode`: `longform` in the long fixture; **absent** in the short fixture
  (absence means short-form).
- `sections`: longform chapters, each `{at, duration, title}`.
- `output`: `{aspect, width, height}` — render geometry
  (`aspect: source` keeps the source aspect).
- `hook` / `title` / `rationale`: plan metadata.

`reelforge render <edl> -o out.mp4` validates the EDL (via `reelforge.edl.from_obj`)
and renders it without touching ASR or the LLM.
