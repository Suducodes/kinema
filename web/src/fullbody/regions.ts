/** Body regions for summarising 416 muscles, and readable names for the common ones. */
export const REGIONS: [string, RegExp][] = [
  ['Calves', /^(gaslat|gasmed|soleus|tibpost|fdl|fhl|perlong|perbrev)_/],
  ['Shins', /^(tibant|edl|ehl)_/],
  ['Quadriceps', /^(recfem|vaslat|vasmed|vasint)_/],
  ['Hamstrings', /^(bflh|bfsh|semimem|semiten)_/],
  ['Glutes', /^(glmax\d|glmed\d|glmin\d|tfl|piri)_/],
  ['Adductors', /^(add\w+|grac)_/],
  ['Hip flexors', /^(iliacus|psoas|sart)_/],
  ['Back', /^(IL_|LTpT_|LTpL_|MF_|QL_)/],
  ['Abdomen', /^(rect_abd|EO\d|IO\d)_/],
  ['Deep trunk', /^Ps_/],
  ['Shoulder', /^(DELT\d|SUPSP|INFSP|SUBSC|TMIN|TMAJ|PECM\d|LAT\d|CORB)(_left)?$/],
  ['Upper arm', /^(TRIlong|TRIlat|TRImed|ANC|BIClong|BICshort|BRA)(_left)?$/],
  ['Forearm & hand', /./],
];

const PRETTY: Record<string, string> = {
  recfem: 'Rectus femoris', vaslat: 'Vastus lateralis', vasmed: 'Vastus medialis', vasint: 'Vastus intermedius',
  bflh: 'Biceps femoris (long)', bfsh: 'Biceps femoris (short)', semimem: 'Semimembranosus', semiten: 'Semitendinosus',
  glmax1: 'Gluteus maximus 1', glmax2: 'Gluteus maximus 2', glmax3: 'Gluteus maximus 3', glmed1: 'Gluteus medius 1', glmed2: 'Gluteus medius 2', glmed3: 'Gluteus medius 3',
  glmin1: 'Gluteus minimus 1', glmin2: 'Gluteus minimus 2', glmin3: 'Gluteus minimus 3', tfl: 'Tensor fasciae latae', piri: 'Piriformis',
  addbrev: 'Adductor brevis', addlong: 'Adductor longus', addmagDist: 'Adductor magnus (distal)', addmagIsch: 'Adductor magnus (ischial)',
  addmagMid: 'Adductor magnus (middle)', addmagProx: 'Adductor magnus (proximal)', grac: 'Gracilis', iliacus: 'Iliacus', psoas: 'Psoas', sart: 'Sartorius',
  gaslat: 'Gastrocnemius (lateral)', gasmed: 'Gastrocnemius (medial)', soleus: 'Soleus', tibpost: 'Tibialis posterior', tibant: 'Tibialis anterior',
  fdl: 'Flexor digitorum longus', fhl: 'Flexor hallucis longus', perlong: 'Peroneus longus', perbrev: 'Peroneus brevis', edl: 'Extensor digitorum longus', ehl: 'Extensor hallucis longus',
  rect_abd: 'Rectus abdominis', DELT1: 'Deltoid (front)', DELT2: 'Deltoid (middle)', DELT3: 'Deltoid (back)', SUPSP: 'Supraspinatus', INFSP: 'Infraspinatus',
  SUBSC: 'Subscapularis', TMIN: 'Teres minor', TMAJ: 'Teres major', PECM1: 'Pectoralis major 1', PECM2: 'Pectoralis major 2', PECM3: 'Pectoralis major 3',
  LAT1: 'Latissimus dorsi 1', LAT2: 'Latissimus dorsi 2', LAT3: 'Latissimus dorsi 3', CORB: 'Coracobrachialis', TRIlong: 'Triceps (long)', TRIlat: 'Triceps (lateral)',
  TRImed: 'Triceps (medial)', ANC: 'Anconeus', BIClong: 'Biceps (long)', BICshort: 'Biceps (short)', BRA: 'Brachialis', BRD: 'Brachioradialis',
};

export function regionOf(name: string) { return REGIONS.find(([, re]) => re.test(name))![0]; }

export function prettyName(name: string) {
  const base = name.replace(/_left$|_[rl]$/, '');
  if (PRETTY[base]) return PRETTY[base];
  const fam: [RegExp, string][] = [[/^IL_/, 'Iliocostalis'], [/^LTp/, 'Longissimus'], [/^MF_/, 'Multifidus'], [/^QL_/, 'Quadratus lumborum'], [/^EO/, 'External oblique'],
    [/^IO/, 'Internal oblique'], [/^Ps_/, 'Psoas (lumbar)']];
  for (const [re, n] of fam) if (re.test(base)) return `${n} ${base.replace(/^[A-Za-z]+_?/, '').replace(/_/g, ' ')}`.trim();
  return base;
}
