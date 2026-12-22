# Packs the elevation grid for the site: ../terrain-data.js (699 KB of base64) -> terrain.json (about a third of that), losslessly.
# Only needed again if the terrain itself changes; build.py reads terrain.json. unpackTerrain() in app.js is the other half.
#   python3 pack-terrain.py
# Each height is guessed from the ones already known to its west and north, and only the miss is stored. Misses are small, so they
# take few bits: a Rice code, whose size k follows the misses just before it.
import array, base64, json, os, re
SRC = os.path.dirname(os.path.abspath(__file__))

def guess(h, i, N):                        # carry on the slope: half from the tilt of the last square, half from the last two steps west and north
    r, c = divmod(i, N)
    if not i: return 0
    w = h[i - 1] if c else h[i - N]
    n = h[i - N] if r else w
    nw = h[i - N - 1] if r and c else n if r else w
    ww = h[i - 2] if c > 1 else w
    nn = h[i - 2 * N] if r > 1 else n
    return (2 * (w + n - nw) + (2 * w - ww) + (2 * n - nn)) >> 2

def pack(h, N):
    bits, mean = [], 64 * 16
    for i, v in enumerate(h):
        miss = v - guess(h, i, N)
        z = miss * 2 if miss >= 0 else -miss * 2 - 1
        k = max(0, (mean >> 4).bit_length() - 1)
        q = z >> k
        bits.append('1' * q + '0' + (format(z & ((1 << k) - 1), f'0{k}b') if k else ''))
        mean += z - (mean >> 4)
    s = ''.join(bits); s += '0' * (-len(s) % 8)
    return int(s, 2).to_bytes(len(s) // 8, 'big')

def unpack(data, N):
    s = format(int.from_bytes(data, 'big'), f'0{len(data) * 8}b'); h, p, mean = [], 0, 64 * 16
    for i in range(N * N):
        k = max(0, (mean >> 4).bit_length() - 1); e = s.index('0', p); q = e - p; p = e + 1
        z = (q << k) | (int(s[p:p + k], 2) if k else 0); p += k; mean += z - (mean >> 4)
        h.append(guess(h, i, N) + ((z >> 1) if z % 2 == 0 else -((z + 1) >> 1)))
    return h

if __name__ == '__main__':
    line = [l for l in open(os.path.join(SRC, '..', 'terrain-data.js'), encoding='utf-8').read().split('\n') if l.startswith('window.MTW_DEM')][0]
    heights = array.array('H'); heights.frombytes(base64.b64decode(re.search(r'data:"([^"]+)"', line).group(1)))
    size = int(re.search(r'size:(\d+)', line).group(1)); packed = pack(heights, size)
    assert unpack(packed, size) == list(heights), 'the packed terrain does not unpack to the original'
    out = {'size': size, 'km': float(re.search(r'extentMeters:([\d.]+)', line).group(1)) / 1000, 'center': json.loads(re.search(r'center:(\[[^\]]+\])', line).group(1)),
           'scale': float(re.search(r'scale:([\d.]+)', line).group(1)), 'data': base64.b64encode(packed).decode()}
    json.dump(out, open(os.path.join(SRC, 'terrain.json'), 'w'), separators=(',', ':'))
    print(f'terrain.json: {len(out["data"]):,} characters, unpacks exactly')
