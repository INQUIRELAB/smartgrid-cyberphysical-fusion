"""
EXPERIMENT 21 - DC testbed with reactances in per unit.
exp3_run.py, exp3b, exp4_run.py and exp4b build H from line reactances in ohms and transformer
vk_percent on the transformer's own base. Buses 6 and 9-14 of case14 sit at 0.208 kV, so ohms mix
voltage levels. Here the same scripts run unchanged except for the two reactance lines:
  x_line = x_ohm / (vn_kv^2 / sn_mva),  x_trafo = vk_percent/100 * sn_mva / sn_trafo.
Outputs go to results/exp21; the originals are not touched.
Usage: python3 exp21_dc_perunit_check.py exp3_run.py [seed offset] | exp4b_taxonomy_ci.py
"""
import sys, re
def patched(path):
    s = open(path).read()
    s, a = re.subn(r"x=l\.x_ohm_per_km\*l\.length_km", "x=l.x_ohm_per_km*l.length_km/(net.bus.vn_kv.at[int(l.from_bus)]**2/net.sn_mva)", s)
    s, b = re.subn(r"z=t\.vk_percent/100\.0", "z=t.vk_percent/100.0*net.sn_mva/t.sn_mva", s)
    assert a >= 1 and b >= 1, (path, a, b)
    return re.sub(r"""OUT\s*=\s*["']results["']""", 'OUT="results/exp21"', s)
if __name__ == "__main__":
    sys.argv = sys.argv[1:]; s = patched(sys.argv[0]); assert 'results/exp21' in s, "output folder not redirected"
    exec(compile(s, sys.argv[0], "exec"), {"__name__": "__main__"})
