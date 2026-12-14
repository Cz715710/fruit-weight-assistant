// Only for the bundled synthetic still. Never use fixture geometry with a real capture.
export const card = {
  id: 'iso-id1-card-long',
  label: '标准卡片长边',
  length_mm: 85.6,
  measurement_line: [
    [594, 866],
    [1067, 800],
  ],
  polygon: [
    [594, 866],
    [1067, 800],
    [1107, 1081],
    [632, 1146],
  ],
};
export function practiceFruit() {
  return [
    [388, 297, 150, 141],
    [841, 254, 146, 148],
    [514, 598, 145, 147],
    [989, 583, 143, 140],
    [334, 950, 150, 149],
  ].map(([x, y, rx, ry], i) => ({
    instance_id: 'i' + (i + 1),
    occluded: false,
    occluded_side: 'none',
    mask: Array.from({ length: 48 }, (_, k) => {
      const t = (k * Math.PI) / 24;
      return [Math.round(x + rx * Math.cos(t)), Math.round(y + ry * Math.sin(t))];
    }),
  }));
}
export function practiceCapture(order, canvas, line) {
  if (
    order.mode !== 'practice' ||
    order.species !== 'orange' ||
    canvas.width !== 1254 ||
    canvas.height !== 1254
  )
    throw new Error('请从首页重新打开五橘练习。');
  const [[x, y], [u, v]] = line;
  return {
    stage: 'first',
    analysis: 'manual',
    image_data: canvas.toDataURL('image/jpeg', 0.9),
    evidence: {
      reference: { reference_id: card.id, reference_length_px: Math.hypot(x - u, y - v) },
      instances: practiceFruit(),
      quality: { focus_ok: true, exposure_ok: true },
    },
  };
}
