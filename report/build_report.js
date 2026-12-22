// Génère report/rapport.docx à partir de results/tables/*.csv et results/figures/*.png
//   node report/build_report.js
// À relancer après l'évaluation finale (notebook 05) : les tableaux, figures et phrases
// d'analyse chiffrées se mettent à jour automatiquement.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, HeadingLevel, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const RES = path.join(ROOT, "results");
const C = { navy: "1F3A5F", green: "1E6E50", blue: "257DE0", orange: "F47230", gray: "5F6B7A", light: "F3F5F8" };
const PAGE_W = 11906, MARGIN = 1134, CONTENT_W = PAGE_W - 2 * MARGIN; // A4, marges 2 cm

// ------------------------------------------------------------------ données
function readCSV(f) {
  const p = path.join(RES, "tables", f);
  if (!fs.existsSync(p)) return [];
  const [head, ...lines] = fs.readFileSync(p, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], isNaN(+v) || v === "" ? v : +v])));
}
const info = fs.existsSync(path.join(RES, "tables", "run_info.json"))
  ? JSON.parse(fs.readFileSync(path.join(RES, "tables", "run_info.json"), "utf8")) : {};
const summary = readCSV("summary_by_method.csv");
const study = readCSV("mask_size_study.csv");
const LABEL = { telea: "OpenCV Telea", ns: "OpenCV Navier-Stokes", gan: "GAN", vqvae_pixelcnn: "VQ-VAE + PixelCNN" };
const f2 = (v, d = 2) => (v === undefined || v === "" || v === null ? "-" : (+v).toFixed(d));

// ------------------------------------------------------------------ briques de mise en page
const P = (text, o = {}) => new Paragraph({ spacing: { after: 100, line: 276 }, alignment: o.align || AlignmentType.JUSTIFIED,
  children: runs(text, o) });
function runs(text, o = {}) { // **gras** en ligne
  return String(text).split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) => s.startsWith("**")
    ? new TextRun({ text: s.slice(2, -2), bold: true, color: o.color, size: o.size })
    : new TextRun({ text: s, color: o.color, size: o.size, italics: o.italics }));
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 }, children: runs(t) });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: C.gray })] });

function callout(kind, title, lines) {
  const sty = { info: [C.blue, "E8F1FB"], clair: [C.green, "E6F4EE"], warn: [C.orange, "FDF0E6"] }[kind];
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: sty[1], color: "auto" },
      margins: { top: 100, bottom: 100, left: 180, right: 180 },
      borders: { top: none, bottom: none, right: none, left: { style: BorderStyle.SINGLE, size: 24, color: sty[0] } },
      children: [new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: title, bold: true, color: sty[0] })] }),
        ...lines.map((l) => new Paragraph({ spacing: { after: 40 }, children: runs(l, { size: 20 }) }))],
    })] })] });
}
const gap = () => new Paragraph({ spacing: { after: 80 }, children: [] });

function table(headers, rows, widths, highlightCol = null) {
  const border = { style: BorderStyle.SINGLE, size: 4, color: "C9D1DB" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (t, w, head, i) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: { type: ShadingType.CLEAR, color: "auto", fill: head ? C.navy : i % 2 ? "FFFFFF" : C.light },
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), bold: head, color: head ? "FFFFFF" : "000000", size: 18 })] })],
  });
  return new Table({ width: { size: widths.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, j) => cell(h, widths[j], true)) }),
      ...rows.map((r, i) => new TableRow({ children: r.map((v, j) => cell(v, widths[j], false, i)) }))] });
}

function pngSize(p) { const b = fs.readFileSync(p); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function figure(name, cap, widthFrac = 1) {
  const p = path.join(RES, "figures", name);
  if (!fs.existsSync(p)) return [P(`[Figure manquante : results/figures/${name} - lancer le notebook 05]`, { italics: true })];
  const [w, h] = pngSize(p);
  const W = Math.round((CONTENT_W / 1440) * 96 * widthFrac);
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(p), transformation: { width: W, height: Math.round(W * h / w) } })] }),
  caption(cap)];
}

// ------------------------------------------------------------------ analyse chiffrée automatique
function analysis() {
  const out = [];
  if (!study.length) return [P("Résultats à venir : lancer `python -m src.evaluate`.")];
  const ratios = [...new Set(study.map((r) => r.ratio))].sort();
  const lo = ratios[0], hi = ratios[ratios.length - 1];
  const at = (m, r) => study.find((s) => s.method === m && s.ratio === r);
  const methods = [...new Set(study.map((r) => r.method))];
  const best = (r, k, asc = false) => methods.map((m) => [m, at(m, r)[k]]).sort((a, b) => asc ? a[1] - b[1] : b[1] - a[1])[0];
  const [bm, bv] = best(hi, "psnr_hole");
  out.push(bullet(`Avec la plus grande zone manquante (${Math.round(hi * 100)} %), la méthode la plus fidèle dans le trou est **${LABEL[bm]}** (PSNR du trou = ${f2(bv)} dB).`));
  methods.forEach((m) => {
    const a = at(m, lo), b = at(m, hi);
    out.push(bullet(`**${LABEL[m]}** : PSNR du trou ${f2(a.psnr_hole)} dB à ${Math.round(lo * 100)} % contre ${f2(b.psnr_hole)} dB à ${Math.round(hi * 100)} % (perte de ${f2(a.psnr_hole - b.psnr_hole)} dB) ; SSIM de l'image entière ${f2(a.ssim, 3)} contre ${f2(b.ssim, 3)}.`));
  });
  if (study[0].lpips !== undefined && study[0].lpips !== "") {
    const [lm, lv] = best(hi, "lpips", true);
    out.push(bullet(`En distance perçue (LPIPS, plus bas = mieux) à ${Math.round(hi * 100)} %, la meilleure méthode est **${LABEL[lm]}** (${f2(lv, 3)}).`));
  }
  const div = methods.filter((m) => at(m, hi).div_l1 > 0).map((m) => `${LABEL[m]} : ${f2(at(m, hi).div_l1, 3)}`);
  if (div.length) out.push(bullet(`Diversité entre les 4 propositions à ${Math.round(hi * 100)} % (L1 moyen dans le trou) : ${div.join(" ; ")}. Les méthodes OpenCV sont déterministes (diversité nulle).`));
  return out;
}

// ------------------------------------------------------------------ contenu
const synthetic = info.synthetic_data !== false;
const children = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 120 },
    children: [new TextRun({ text: "Restaurer le patrimoine par inpainting", bold: true, size: 44, color: C.navy })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 },
    children: [new TextRun({ text: "Méthode simple, GAN et VQ-VAE + PixelCNN sur des zelliges marocains", size: 26, color: C.green })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Ahmed Slimi · Abderrahman Amaoulouden", bold: true, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [new TextRun({ text: "EMSI Rabat · 5IIR IADATA · IA générative visuelle · Projet 1", size: 20, color: C.gray })] }),
];
if (synthetic) children.push(callout("warn", "Attention : version de validation du pipeline",
  ["Les chiffres et figures de cette version viennent de **zelliges procéduraux (synthétiques) en 64 × 64**, avec des entraînements très courts sur CPU. Ils prouvent que tout le pipeline fonctionne, mais **ce ne sont pas les résultats finaux**.",
   "Pour la version finale : entraîner sur le jeu Kaggle (notebooks 03-05 sur Colab), puis relancer `node report/build_report.js`. Cet encadré disparaît automatiquement."]), gap());

children.push(
  H1("1. Objectif du projet"),
  P("Un zellige, un motif ou un manuscrit ancien peut être abîmé : un carreau tombé, une tache, une fissure. **L'inpainting** consiste à compléter la zone manquante d'une image. Notre objectif, tel que fixé par le sujet : **le modèle reçoit une image abîmée et propose plusieurs façons cohérentes de compléter la zone manquante.**"),
  P("Nous avons : (1) constitué un jeu d'images de zelliges libres de droits, (2) créé artificiellement des zones manquantes, (3) comparé **une méthode simple, un GAN et une méthode VQ-VAE + PixelCNN**, et (4) étudié **l'effet de la taille de la zone manquante**. Tout tourne sur Google Colab ou Kaggle avec moins de 12 Go de mémoire GPU."),
  callout("clair", "En clair : l'analogie du restaurateur", [
    "Imaginez un artisan face à un mur de zellige où il manque des carreaux. La **méthode simple** étale les couleurs voisines vers l'intérieur, comme un enduit. Le **GAN** est un faussaire entraîné face à un expert qui doit deviner si c'est faux : il apprend à rendre la retouche invisible. Le **VQ-VAE + PixelCNN** découpe d'abord le mur en un « alphabet » de pièces typiques, puis choisit les pièces manquantes une par une, comme on complète un mot croisé. Avec ces deux derniers, relancer le tirage donne d'autres propositions."]),
  gap(),

  H1("2. Données"),
  table(["Élément", "Choix"], [
    ["Jeu principal", "Moroccan Zellige (Kaggle), environ 1 560 fichiers ; 1 000 à 1 500 images utilisées"],
    ["Complément", "Wikimedia Commons (CC0 / CC BY / CC BY-SA), plusieurs patches par image source"],
    ["Format", "Recadrage carré central, redimensionnement 128 × 128 (64 × 64 pour la validation CPU)"],
    ["Découpage", "70 % entraînement / 15 % validation / 15 % test (graine fixe, fichier versionné)"],
    ["Masques", "Carré aléatoire, carré central, irrégulier (traits) × 10 %, 20 %, 40 % de l'image"],
    ["Traçabilité", "data/sources.csv : fichier, auteur, URL, licence de chaque image"],
  ], [2200, CONTENT_W - 2200]),
  gap(),
  P("Les masques de test sont **déterministes** : la même image reçoit exactement le même trou pour toutes les méthodes, ce qui rend la comparaison équitable. Leur couverture réelle est vérifiée par un test automatique (écart inférieur à 2 points). Pendant l'entraînement, les masques sont tirés au hasard (type et taille entre 5 et 45 %), avec des rotations de 90° et des symétries, qui respectent la géométrie naturelle du zellige."),

  H1("3. Les trois méthodes comparées"),
  H2("3.1 Méthode simple : OpenCV (Telea, Navier-Stokes)"),
  P("Sans apprentissage, ces algorithmes propagent les pixels du bord du trou vers son centre (Telea : marche rapide pondérée ; Navier-Stokes : prolongement des lignes de niveau, comme un fluide). Ils sont rapides et déterministes, donc **une seule proposition** possible. Ils servent de point de comparaison minimal."),
  H2("3.2 GAN à propositions multiples"),
  P("**Générateur** : un U-Net (encodeur-décodeur avec connexions de saut) reçoit l'image trouée, le masque et un **bruit z**. Son bloc central utilise des convolutions dilatées pour voir loin autour du trou. **Discriminateur** : un PatchGAN avec normalisation spectrale, qui juge le réalisme de chaque petite zone. **Pertes** : L1 pondérée (6 dans le trou, 1 ailleurs), perte adversariale *hinge*, et perte **mode seeking** (Mao et al., 2019), qui force deux bruits z différents à donner deux complétions différentes. Sans elle, un GAN conditionnel a tendance à ignorer z et à toujours proposer la même image."),
  H2("3.3 VQ-VAE + PixelCNN"),
  P("**Étape 1, VQ-VAE** : l'encodeur transforme l'image 128 × 128 en une grille 32 × 32 ; chaque case est remplacée par le vecteur le plus proche d'un dictionnaire de 512 « codes visuels ». Le décodeur reconstruit l'image à partir de ces codes. Le dictionnaire est mis à jour par moyenne mobile (EMA), initialisé sur de vraies sorties de l'encodeur, et les codes inutilisés sont relancés. Sans cela, nous avons observé un **effondrement** : seuls 18 codes sur 128 servaient (perplexité 18), contre plus de 200 sur 256 après correction."),
  P("**Étape 2, PixelCNN conditionnel** : un Gated PixelCNN (piles verticale et horizontale, sans angle mort) prédit les codes manquants **dans l'ordre de lecture**. Nous lui avons ajouté un **réseau de conditionnement non causal** qui voit tous les codes connus, y compris ceux situés **sous** et **à droite** du trou. Un PixelCNN classique ne voit que le haut et la gauche, donc le bas du trou ne se raccorderait pas au motif. Un test automatique vérifie que chaque case ne « voit » jamais les cases futures. **Inférence** : on tire chaque code au sort selon les probabilités prédites, donc chaque tirage donne une complétion différente. On décode, puis on ne remplace que les pixels du trou."),
  callout("info", "Pourquoi cette méthode donne naturellement plusieurs propositions", [
    "Le PixelCNN ne donne pas « la » réponse : il donne une **distribution de probabilités** sur les 512 codes possibles pour chaque case. Tirer au sort dans cette distribution, c'est comme lancer un dé pipé : les pièces plausibles sortent souvent, mais pas toujours les mêmes. La **température** règle l'audace : plus basse, les propositions sont plus sûres ; plus haute, elles sont plus variées."]),
  gap(),

  H1("4. Protocole d'évaluation"),
  table(["Mesure", "Ce qu'elle dit", "Sens"], [
    ["PSNR (image / trou)", "Fidélité pixel à pixel par rapport à l'original", "plus haut = mieux"],
    ["SSIM", "Similarité de structure (contours, contrastes)", "plus haut = mieux"],
    ["LPIPS", "Distance perçue par un réseau de neurones (proche de l'œil humain)", "plus bas = mieux"],
    ["L1 dans le trou", "Erreur moyenne des pixels reconstruits", "plus bas = mieux"],
    ["Meilleure des 4", "PSNR de la meilleure proposition", "plus haut = mieux"],
    ["Diversité", "Différence moyenne entre les 4 propositions", "> 0 attendu"],
    ["Temps, VRAM, paramètres", "Coût de la méthode", "plus bas = mieux"],
  ], [2400, 5200, CONTENT_W - 7600]),
  gap(),
  P(`Chaque image de test passe par **9 configurations** (3 types × 3 tailles) et chaque méthode produit **4 propositions**. Les mesures de fidélité sont moyennées sur les 4 propositions. ${info.n_test_images ? `Cette version porte sur ${info.n_test_images} images de test (${info.size} × ${info.size} px, ${info.gpu || "CPU"}).` : ""}`),
  callout("info", "À retenir : fidélité et diversité tirent en sens opposés", [
    "Pour un grand trou, il existe plusieurs complétions correctes. Une méthode qui propose une **autre** variante plausible du motif est pénalisée par le PSNR, alors qu'elle est utile. C'est pourquoi nous mesurons aussi LPIPS, la meilleure des 4 propositions et la diversité, et pas seulement le PSNR."]),

  H1("5. Résultats"),
  H2("5.1 Comparaison globale"),
);
if (summary.length) {
  const hasL = summary[0].lpips !== undefined && summary[0].lpips !== "";
  const hdr = ["Méthode", "PSNR", "PSNR trou", "SSIM", ...(hasL ? ["LPIPS"] : []), "Meilleure/4", "Diversité", "Temps (s)", "Param. (M)"];
  const rows = summary.map((r) => [LABEL[r.method] || r.method, f2(r.psnr), f2(r.psnr_hole), f2(r.ssim, 3),
    ...(hasL ? [f2(r.lpips, 3)] : []), f2(r.psnr_best), f2(r.div_l1, 3), f2(r.time_s, 3),
    info.params_M && info.params_M[r.method] !== undefined && info.params_M[r.method] !== null ? f2(info.params_M[r.method]) : "-"]);
  const first = 2100, rest = Math.floor((CONTENT_W - first) / (hdr.length - 1));
  children.push(table(hdr, rows, [first, ...Array(hdr.length - 1).fill(rest)]),
    caption("Tableau 1 - Moyennes sur toutes les configurations de masque (4 propositions par image). Temps = 4 propositions."));
}
children.push(...figure("qualitative_comparison.png", "Figure 1 - Comparaison qualitative (une proposition par méthode).", 0.78));
children.push(...figure("multiple_proposals.png", "Figure 2 - Quatre propositions pour un même trou central de 20 %.", 0.9));

children.push(
  H1("6. Effet de la taille de la zone manquante"),
  ...figure("mask_size_psnr_hole.png", "Figure 3 - PSNR dans le trou selon la taille et le type de masque.", 1),
  ...(fs.existsSync(path.join(RES, "figures", "mask_size_lpips.png"))
    ? figure("mask_size_lpips.png", "Figure 4 - LPIPS selon la taille et le type de masque.", 1)
    : figure("mask_size_ssim.png", "Figure 4 - SSIM de l'image entière selon la taille et le type de masque.", 1)),
);
if (study.length) {
  const ratios = [...new Set(study.map((r) => r.ratio))].sort();
  const methods = [...new Set(study.map((r) => r.method))];
  const rows = methods.map((m) => [LABEL[m], ...ratios.map((q) => { const s = study.find((x) => x.method === m && x.ratio === q); return `${f2(s.psnr_hole)} dB / ${f2(s.ssim, 3)}`; })]);
  children.push(table(["Méthode", ...ratios.map((q) => `${Math.round(q * 100)} %`)], rows,
    [2600, ...Array(ratios.length).fill(Math.floor((CONTENT_W - 2600) / ratios.length))]),
  caption("Tableau 2 - PSNR du trou / SSIM image entière selon la taille du masque (tous types confondus)."));
}
children.push(H2("Lecture des résultats (générée à partir des chiffres)"), ...analysis(),
  P("**Interprétation attendue.** Plus le trou est grand, plus il faut **inventer** du motif au lieu de **prolonger** les bords. Les méthodes simples, qui ne font que diffuser les couleurs voisines, produisent alors un flou caractéristique. Le **carré central** est le cas le plus difficile : il est loin de tous les bords de l'image. Les **masques irréguliers** sont les plus faciles à taille égale, car chaque pixel manquant reste proche d'un pixel connu."),

  H1("7. Coût, limites et éthique"),
  P(`**Coût.** Les modèles sont volontairement compacts. Le pic de mémoire GPU de chaque entraînement est journalisé dans checkpoints/*/log.csv et reste très inférieur à la limite de 12 Go. Le PixelCNN est la méthode la plus lente à l'inférence : il faut un passage du réseau par code manquant, ce qui rend son temps proportionnel à la taille du trou.`),
  bullet("**Résolution limitée** (128 × 128) et petit jeu : les détails fins et les grands trous centraux restent difficiles."),
  bullet("**VQ-VAE** : la reconstruction avec perte limite la netteté de la zone complétée."),
  bullet("**Biais de domaine** : le modèle reproduit les styles et couleurs du jeu (certaines villes, certains ateliers) et peut uniformiser les variations régionales."),
  bullet("**Authenticité** : une complétion est une hypothèse plausible, pas une vérité historique. C'est pourquoi la démo affiche un avertissement et propose plusieurs variantes. Pour un manuscrit, le modèle invente des formes, pas un texte fiable."),
  bullet("**Licences** : uniquement des images libres ; auteur, URL et licence conservés pour chaque image (docs/LICENCES.md)."),

  H1("8. Démonstration et organisation"),
  P("**Démo (demo/app.py, Gradio)** : l'utilisateur charge une image, **peint la zone abîmée**, choisit la méthode et obtient **quatre propositions**, avec le temps de calcul. Changer la graine donne de nouvelles propositions. Une courte vidéo est fournie dans demo/."),
  P("**Dépôt GitHub** : README, notebooks numérotés (01 données → 06 démo), code réutilisable dans src/, paramètres dans configs/, script de téléchargement et fiche des données dans data/, résultats dans results/, fiche du modèle, licences et éthique dans docs/. Le travail est réparti en **issues** (docs/REPARTITION_TACHES.md) et suivi chaque semaine (docs/JOURNAL.md). Données et poids ne sont jamais versionnés."),

  H1("9. Conclusion"),
  P("Nous avons construit une chaîne complète et reproductible d'inpainting du patrimoine : données traçables, masques contrôlés, trois familles de méthodes, évaluation chiffrée et démonstration. Les méthodes simples suffisent pour les petites lacunes. Les méthodes génératives deviennent utiles quand le trou grandit, parce qu'elles peuvent **inventer du motif** et proposer **plusieurs** restaurations plausibles. **Perspectives** : passer à 256 × 256, utiliser un transformeur (MaskGIT) à la place du PixelCNN pour accélérer l'échantillonnage, et comparer avec un modèle de diffusion."),

  H2("Références"),
  P("van den Oord et al., Neural Discrete Representation Learning (VQ-VAE), NeurIPS 2017. · van den Oord et al., Conditional Image Generation with PixelCNN Decoders, NeurIPS 2016. · Pathak et al., Context Encoders, CVPR 2016. · Isola et al., Image-to-Image Translation (PatchGAN), CVPR 2017. · Mao et al., Mode Seeking GANs, CVPR 2019. · Telea, An Image Inpainting Technique Based on the Fast Marching Method, 2004. · Zhang et al., LPIPS, CVPR 2018.", { size: 18 }),
);

const doc = new Document({
  creator: "Ahmed Slimi, Abderrahman Amaoulouden",
  title: "Restaurer le patrimoine par inpainting",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Calibri", size: 30, bold: true, color: C.navy },
        paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: C.green, space: 2 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Calibri", size: 24, bold: true, color: C.green },
        paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Projet 1 · Restaurer le patrimoine par inpainting · page ", size: 16, color: C.gray }),
      new TextRun({ children: [PageNumber.CURRENT], size: 16, color: C.gray })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, "rapport.docx"), b); console.log("report/rapport.docx écrit"); });
