'use strict';

window.drawAdaptiveEvidence = (ctx, study, model, width = 2) => {
  if (!study) return;
  const row = study.history.findLast(item => item.model === model);
  ctx.save();
  ctx.lineWidth = width;
  function rectangle(box, color, dashed) {
    if (!box) return;
    const [l, t, r, b] = box;
    ctx.strokeStyle = color;
    ctx.setLineDash(dashed ? [5*width, 3*width] : []);
    ctx.strokeRect(l, t, r-l, b-t);
  }
  function route(points, color, dashed = false) {
    if (!points?.length) return;
    ctx.setLineDash(dashed ? [3*width, 2*width] : []);
    ctx.strokeStyle = color;
    ctx.beginPath();
    points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.stroke();
  }
  rectangle(study.initial_roi, '#b7c1d0', true);
  rectangle(study.final_roi, '#66deff', false);
  if (row) {
    route(row.legacy.centerline_xy, '#bcc3ce', true);
    route(row.trace.centerline_xy, '#9dff96');
    for (const p of row.trace.competing_paths_xy) {
      ctx.fillStyle = '#f784d4';
      for (const [x,y] of p) ctx.fillRect(x-width/2, y-width/2, width, width);
    }
    for (const p of row.trace.hypothesized_gaps_xy) route(p, '#ffd36d', true);
    if (row.trace.attachment_xy) {
      ctx.fillStyle = '#fff1aa';
      ctx.beginPath(); ctx.arc(...row.trace.attachment_xy, 2*width, 0, 2*Math.PI); ctx.fill();
    }
  }
  ctx.restore();
};
