# Builds two self-contained pages from the sources in this folder:
#   ../summit-stake.html         the site Integration/RunSummitStake.py serves: the neural network fills every day, no test bench
#   ../summit-stake-bench.html   the test bench on its own: days typed in by hand, never linked to the model, opened straight from disk
# The sources mark what belongs to only one of them: /*<BENCH>*/ ... /*</BENCH>*/ (or <!--<BENCH>--> in HTML) is bench only,
# /*<LINKED>*/ ... /*</LINKED>*/ is served page only. Everything else is in both.
#   python3 build.py          both pages as they ship
#   python3 build.py --wip    also builds in work in progress (wip/): the SLABS page's chart
# In here: head.html (styles), body.html (markup), app.js (state, router, Home, Docs), avy-model.js + avy.js (Slabs), engine.js + glue.js (the 3D
# mountain), skyline2.json, tuckbowl.json and terrain.json (elevations, packed by pack-terrain.py). Nothing outside this folder is read.
import base64, datetime, json, os, re, struct, sys, zlib
SRC = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(SRC)
WIP_CHART = '--wip' in sys.argv          # the chart on the SLABS page is unfinished: left out unless asked for

def read(*p): return open(os.path.join(SRC, *p), encoding='utf-8').read()
def wip(name): return read('wip', name) if WIP_CHART else ''

sky = json.loads(read('skyline2.json'))
app = (read('app.js')
       .replace('/*__SKYLINE__*/', json.dumps({'layers': sky['layers']}, separators=(',', ':')))
       .replace('/*__TERRAIN__*/', read('terrain.json'))
       .replace('/*__TUCKBOWL__*/', json.dumps(json.loads(read('tuckbowl.json'))))
       .replace('/*__STAGE3__*/', read('avy-model.js') + read('avy.js'))
       .replace('/*__WIP_CHART_JS__*/', wip('slabs-chart.js')))
# the tab icon and the iPhone home-screen icon: the logo badge from app.js, drawn as PNGs and written in as data URLs
def png(rows, colours, scale, size, background=None):
    off = (size - len(rows) * scale) // 2
    def pixel(x, y):
        gx, gy = (x - off) // scale, (y - off) // scale
        ch = rows[gy][gx] if 0 <= gy < len(rows) and 0 <= gx < len(rows[0]) and x >= off and y >= off else '.'
        hexc = colours.get(ch) or background
        return bytes.fromhex(hexc[1:]) + b'\xff' if hexc else b'\0\0\0\0'
    raw = b''.join(b'\0' + b''.join(pixel(x, y) for x in range(size)) for y in range(size))
    chunk = lambda kind, data: struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    out = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(out).decode()
appSource = read('app.js')
badge = json.loads('[' + re.search(r"\n  badge: \[(.*?)\],\n", appSource, re.S).group(1).replace("'", '"') + ']')
colours = {k: v for k, v in re.findall(r"(\w): '(#[0-9a-f]{6})'", re.search(r'const ICON_COL = \{(.*?)\};', appSource).group(1))}
icons = (f'<link rel="icon" type="image/png" sizes="64x64" href="{png(badge, colours, 4, 64)}">\n'
         f'<link rel="apple-touch-icon" href="{png(badge, colours, 10, 180, background="#10494f")}">\n'
         '<meta name="apple-mobile-web-app-title" content="Summit Stake">')
built = datetime.date.today().strftime('%m.%d.%y')
head = read('head.html').replace('/*__WIP_CHART_CSS__*/', wip('slabs-chart.css')).replace('<!--__ICONS__-->', icons)
body = read('body.html').replace('<!--__WIP_CHART_HTML__-->', wip('slabs-chart.html')).replace('/*__BUILD__*/', built)
for marker in ('__SKYLINE__', '__TERRAIN__', '__TUCKBOWL__', '__STAGE3__', '__WIP_CHART_', '__ICONS__', '__BUILD__'):
    assert marker not in head + body + app, 'unreplaced marker ' + marker

def variant(text, keep, drop):
    """Keep the `keep` blocks (markers removed) and cut the `drop` blocks out whole."""
    for name in (keep, drop):
        for o, c in ((f'/*<{name}>*/', f'/*</{name}>*/'), (f'<!--<{name}>-->', f'<!--</{name}>-->')):
            assert text.count(o) == text.count(c), f'unbalanced {o}'
    for o, c in ((f'/*<{drop}>*/', f'/*</{drop}>*/'), (f'<!--<{drop}>-->', f'<!--</{drop}>-->')):
        text = re.sub(re.escape(o) + '.*?' + re.escape(c), '', text, flags=re.S)
    for o, c in ((f'/*<{keep}>*/', f'/*</{keep}>*/'), (f'<!--<{keep}>-->', f'<!--</{keep}>-->')):
        text = text.replace(o, '').replace(c, '')
    assert '<BENCH>' not in text and '<LINKED>' not in text and '</BENCH>' not in text and '</LINKED>' not in text
    return text

# the 3D mountain is one async function that app.js calls when it is first needed; the import map tells it where three.js is
mountain = "'use strict';\n" + read('engine.js') + read('glue.js')
assert '</script' not in mountain + app
THREE = 'https://cdn.jsdelivr.net/npm/three@0.169.0/'
importMap = json.dumps({'imports': {'three': THREE + 'build/three.module.min.js', 'three/addons/': THREE + 'examples/jsm/'}}, indent=2)

def page(keep, drop): return (variant(head, keep, drop) + variant(body, keep, drop)
       + '<script type="importmap">\n' + importMap + '\n</script>\n'
       + '<script>\nconst startMountain = async () => {\n' + mountain + '};\n</script>\n'
       + '<script>\n' + variant(app, keep, drop) + '</script>\n</body>\n</html>\n')

for name, keep, drop in (('summit-stake.html', 'LINKED', 'BENCH'), ('summit-stake-bench.html', 'BENCH', 'LINKED')):
    out = page(keep, drop)
    with open(os.path.join(SITE, name), 'w', encoding='utf-8') as f:
        f.write(out)
    print(f'{name}: {len(out):,} bytes' + (' (with work in progress)' if WIP_CHART else ''))
