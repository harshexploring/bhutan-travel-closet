# How this closet was made, and how to grow it

Part 1 is the prompt to paste into Claude Code next time. Part 2 records what was used, so the result stays the same.

## 1. The prompt

Put new photos in `shirts/`, `pants/` and `jackets/` (add folders such as `shoes/` if you like). Open Claude Code in this folder, change the lines in [brackets], and paste:

```text
Read CLOSET_GUIDE.md first, then look at closet/index.html and tools/. This is my
digital closet. I want to expand it from 14 trip pieces to my whole wardrobe.

What to do
1. Look at every photo in shirts/, pants/, jackets/ [and shoes/]. Skip pieces that
   are already in closet/img. Tell me about any photo too poor to use.
2. Rebuild each new piece from its real photo, front only, using tools/grid.py and
   tools/build.py. Keep the real fabric, prints, logos, buttons and zips. Do not
   redraw or invent clothes. No background may show at the edges.
3. Hang the new pieces in the closet in the same style. With many pieces, group them
   by type and add filters for colour, warmth and occasion.
4. Rate each new piece against the others for colour, and give a short reason for
   each pairing. Update the mix-and-match stage and the combinations grid.
5. Plan outfits for: [everyday, office, a trip to PLACE on DATES, see the PDF].
   For a trip, read the itinerary and use real past temperatures plus the forecast
   for each stop. Match warmth, activity and any dress code. Avoid repeats.
6. Show the days as a carousel, one at a time, never all at once.

How it should work
- Works well on a phone, in light and dark mode.
- Check it yourself on phone and desktop sizes before you say it is done.
- Keep my original photos and PDFs out of Git.
- Push to my existing GitHub repo. Ask before making anything public.
- Update CLOSET_GUIDE.md with anything new you used.
- At the end, tell me what you assumed and what I still need to pack or buy.
```

### Taking better photos

- One piece per photo, front side up, laid flat on a plain sheet in a contrasting colour.
- Fit the whole piece in the frame, including hems, cuffs and hood.
- Shoot from straight above in daylight. Smooth out the creases.
- Open pants fully. Fasten buttons and zips.

## 2. What was used

### Files

| Path | What it is |
|---|---|
| `closet/index.html` | The whole page: plain HTML, CSS and JavaScript, no framework or build step |
| `closet/img/` | The rebuilt garments, as transparent WebP |
| `tools/grid.py` | Turns a photo upright and draws a measuring grid |
| `tools/build.py` | Rebuilds the garments from the photos |
| `tools/looks.py` | Makes the outfit pictures in `looks/` for the README |
| `tools/weather.sh` | Fetches usual and forecast temperatures |
| `shirts/`, `pants/`, `jackets/`, the PDF | Originals, on your computer only (in `.gitignore`) |

Setup, once: `python3 -m venv .venv && .venv/bin/pip install opencv-python-headless numpy scipy`

### How a photo becomes a garment

1. `grid.py` rotates the photo upright and adds the grid.
2. Read the landmarks off the grid by eye: collar, shoulders, armpits, hem and cuffs. Add them to `T` (tops) or `B` (pants) in `build.py`. **Every new piece needs its own landmarks.**
3. OpenCV GrabCut finds the garment, then a colour check removes leftover background near the edges. `PROT` boxes protect labels, buttons and cords from that check.
4. A thin-plate-spline warp (SciPy) moves the real fabric onto a clean, symmetrical shape. Sleeves are warped separately so they hang down.
5. The lighting is evened out and soft edge shading is added.
6. Each shirt also gets a `_torso` image. Each jacket gets `_open` and `_back` images, which is how a shirt shows under an open jacket.

The blue jeans were photographed folded, so one leg is mirrored. That is a special case in `build.py`.

### How the colours are scored

Score out of 100 = 45% shirt with pants + 35% jacket with shirt + 20% jacket with pants. The ratings are in `SP`, `JS` and `JP` in `index.html`. They are styling judgement, based on these rules:

- Light against dark beats two similar tones. Navy with black is a near-miss.
- Neutrals (white, beige, grey, black, navy, denim) go with almost everything.
- One strong colour per outfit. Neighbouring colours, such as rust and brown, are safe.
- One pattern or graphic at a time.
- Repeat a colour once, such as cream trousers with cream sleeves.
- Roughly 60% main colour, 30% second, 10% accent.

88 and above is excellent, 80 strong, 72 works, and below that skip it.

### How the days were planned

- Route and stops came from the tour PDF.
- Temperatures came from [Open-Meteo](https://open-meteo.com/), with altitude set for each stop: the average for 24 Dec to 6 Jan over five winters, plus the forecast read on 24 Dec 2026.
- Each piece has a warmth score from 1 to 5. The coldest days got the warmest pieces.
- Activity and dress code came next: stretch pants for the hike, a collar for the dzong.

### Look of the page

- Fonts: Young Serif for headings, Figtree for text (Google Fonts).
- Colours: oxblood `#5b1420`, marigold `#f4b02e`, white, and a walnut wardrobe.

### To add a piece to the page

Add a row to `S` (shirts), `P` (pants) or `J` (jackets) in `index.html`, then add its ratings to `SP`, `JS`, `JP` and `JN`. The closet, mixer and grid fill themselves in. The heading "All 90 combinations" and the "14 pieces" line are plain text, so update them too. The day plan is the `D` list.
