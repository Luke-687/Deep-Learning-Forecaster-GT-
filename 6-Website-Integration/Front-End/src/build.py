# Builds two self-contained pages from the sources in this folder:
#   ../summit-stake.html         the site Integration/RunSummitStake.py serves: the neural network fills every day, no test bench
#   ../summit-stake-bench.html   the test bench on its own: days typed in by hand, never linked to the model, opened straight from disk
# The sources mark what belongs to only one of them: /*<BENCH>*/ ... /*</BENCH>*/ (or <!--<BENCH>--> in HTML) is bench only,
# /*<LINKED>*/ ... /*</LINKED>*/ is served page only. Everything else is in both.
#   python3 build.py          both pages as they ship
#   python3 build.py --wip    also builds in work in progress (wip/): the SLABS page's 14-day chart
import json, os, re, sys
SRC = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(SRC)
WIP_CHART = '--wip' in sys.argv          # the 14-day chart on the SLABS page is unfinished: left out unless asked for

def read(*p): return open(os.path.join(SRC, *p), encoding='utf-8').read()
def wip(name): return read('wip', name) if WIP_CHART else ''

# the 3D engine comes from the earlier standalone page; it gets small patches for this site
src = open(os.path.join(SITE, 'mount-washington-snow-forecaster.html'), encoding='utf-8').read()
a = src.index('<script type="module">\n') + len('<script type="module">\n')
b = src.index('// =====================================================================\n// Snow system API')
engine = src[a:b]
# engine patches for this site: the sun is computed from the real date and solar time, and relief is fixed at 1x
for old, new in [
    ("function updateAtmosphere(hours, overcast) {", "let sunDeclination = -20.5;                // degrees; set from today's date by the mountain page\nfunction updateAtmosphere(hours, overcast) {"),
    ("  // Solar geometry for 44.27N in late November (declination ≈ -20°)\n", "  // Solar geometry for 44.27N: hours = local apparent solar time, declination from the date\n"),
    ("dec = THREE.MathUtils.degToRad(-20.5);", "dec = THREE.MathUtils.degToRad(sunDeclination);"),
    ("const ha = THREE.MathUtils.degToRad(15 * (hours - 11.55));", "const ha = THREE.MathUtils.degToRad(15 * (hours - 12));"),
    ("let exag = THREE.MathUtils.clamp(parseFloat(params.get('exag')) || 1.3, 1, 2.5);", "let exag = 1;                              // true relief"),
    # the flake on/off test used aSeed.z, which is also the flake's north-south position, so a thinned
    # snowfall only ever showed the northern strip of the map; use an independent hash of the seed instead
    ("float on = step(aSeed.z, uIntensity);", "float on = step(fract(aSeed.w * 7.31 + aSeed.y * 3.17), uIntensity);"),
]:
    assert engine.count(old) == 1, old
    engine = engine.replace(old, new)

dem = [l for l in open(os.path.join(SITE, 'terrain-data.js'), encoding='utf-8').read().split('\n') if l.startswith('window.MTW_DEM')][0]
sky = json.loads(read('skyline2.json'))
app = (read('app.js')
       .replace('/*__SKYLINE__*/', json.dumps({'layers': sky['layers']}, separators=(',', ':')))
       .replace('/*__TUCKBOWL__*/', json.dumps(json.loads(read('tuckbowl.json'))))
       .replace('/*__STAGE3__*/', read('avy-model.js') + read('avy.js'))
       .replace('/*__WIP_CHART_JS__*/', wip('slabs-chart.js')))
head = read('head.html').replace('/*__WIP_CHART_CSS__*/', wip('slabs-chart.css'))
body = read('body.html').replace('<!--__WIP_CHART_HTML__-->', wip('slabs-chart.html'))
for marker in ('__SKYLINE__', '__TUCKBOWL__', '__STAGE3__', '__WIP_CHART_'):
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

def page(keep, drop): return (variant(head, keep, drop) + variant(body, keep, drop)
       + '<script>\n' + variant(app, keep, drop) + '</script>\n'
       + '<script type="importmap">\n{ "imports": {\n  "three": "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js",\n  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/"\n} }\n</script>\n'
       + '<script type="module">\n' + engine + read('glue.js') + '</script>\n'
       + '<!-- Terrain: 16 × 16 km DEM of Mount Washington (AWS Terrain Tiles / USGS 3DEP), 512², uint16 decimetres, base64.\n     Kept last so the code above stays readable; module scripts run after parsing, so it is defined in time. -->\n'
       + '<script>' + dem + '</script>\n</body>\n</html>\n')

for name, keep, drop in (('summit-stake.html', 'LINKED', 'BENCH'), ('summit-stake-bench.html', 'BENCH', 'LINKED')):
    out = page(keep, drop)
    with open(os.path.join(SITE, name), 'w', encoding='utf-8') as f:
        f.write(out)
    print(f'{name}: {len(out):,} bytes' + (' (with work in progress)' if WIP_CHART else ''))
