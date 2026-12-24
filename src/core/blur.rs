//! 区域模糊：只模糊框与画面的交集，框外像素不动（规格 6/8）。

use super::frame::{Rect, RgbFrame};

/// 对一个矩形区域做模糊（radius 为模糊半径像素，强度）。
/// 源像素取自原帧（含框外邻域，避免边缘生硬），只写回交集内。
pub fn blur_rect(frame: &mut RgbFrame, rect: Rect, radius: u32) {
    let Some((x0, y0, x1, y1)) = rect.intersect_frame(frame.width, frame.height) else {
        return;
    };
    let radius = radius.max(1) as i32;
    // 拷贝带邻域的区域
    let sx0 = (x0 - radius).max(0);
    let sy0 = (y0 - radius).max(0);
    let sx1 = (x1 + radius).min(frame.width as i32);
    let sy1 = (y1 + radius).min(frame.height as i32);
    let sw = (sx1 - sx0) as usize;
    let sh = (sy1 - sy0) as usize;
    let mut buf = vec![0u8; sw * sh * 3];
    for y in 0..sh {
        let src = (((sy0 as usize + y) * frame.width as usize) + sx0 as usize) * 3;
        buf[y * sw * 3..(y + 1) * sw * 3].copy_from_slice(&frame.data[src..src + sw * 3]);
    }
    // 三遍可分离盒式模糊近似高斯
    for _ in 0..3 {
        box_blur_pass(&mut buf, sw, sh, radius as usize, true);
        box_blur_pass(&mut buf, sw, sh, radius as usize, false);
    }
    // 写回交集
    for y in y0..y1 {
        let by = (y - sy0) as usize;
        let src_off = (by * sw + (x0 - sx0) as usize) * 3;
        let dst_off = ((y as usize * frame.width as usize) + x0 as usize) * 3;
        let len = (x1 - x0) as usize * 3;
        frame.data[dst_off..dst_off + len].copy_from_slice(&buf[src_off..src_off + len]);
    }
}

fn box_blur_pass(buf: &mut [u8], w: usize, h: usize, radius: usize, horizontal: bool) {
    let src = buf.to_vec();
    let (outer, inner) = if horizontal { (h, w) } else { (w, h) };
    for o in 0..outer {
        for c in 0..3 {
            // 滑动窗口求和
            let mut sum: i64 = 0;
            let idx = |i: usize| -> usize {
                if horizontal {
                    (o * w + i) * 3 + c
                } else {
                    (i * w + o) * 3 + c
                }
            };
            for i in 0..=radius.min(inner - 1) {
                sum += src[idx(i)] as i64;
            }
            // 窗口左端补齐（边缘复制）
            sum += src[idx(0)] as i64 * radius as i64;
            for i in 0..inner {
                let count = (2 * radius + 1) as i64;
                buf[idx(i)] = (sum / count).clamp(0, 255) as u8;
                let add = (i + radius + 1).min(inner - 1);
                let sub = i as i64 - radius as i64;
                sum += src[idx(add)] as i64;
                sum -= src[idx(sub.max(0) as usize)] as i64;
            }
        }
    }
}

/// 对一组矩形依次模糊。
pub fn blur_rects(frame: &mut RgbFrame, rects: &[Rect], padding: f32, radius: u32) {
    for r in rects {
        blur_rect(frame, r.expand(padding), radius);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_only_inside_rect() {
        let mut f = RgbFrame::new(100, 100);
        // 左半黑右半白，中间有锐边
        for y in 0..100usize {
            for x in 0..100usize {
                let v = if x < 50 { 0 } else { 255 };
                let i = (y * 100 + x) * 3;
                f.data[i] = v;
                f.data[i + 1] = v;
                f.data[i + 2] = v;
            }
        }
        let before = f.data.clone();
        blur_rect(&mut f, Rect::new(40.0, 40.0, 20.0, 20.0), 5);
        // 框外不变
        assert_eq!(f.data[(10 * 100 + 10) * 3], before[(10 * 100 + 10) * 3]);
        assert_eq!(f.data[(90 * 100 + 90) * 3], before[(90 * 100 + 90) * 3]);
        // 框内锐边被抹平：中心附近出现中间灰
        let center = f.data[(50 * 100 + 50) * 3];
        assert!(center > 30 && center < 225, "center={center}");
    }

    #[test]
    fn blur_partially_offscreen() {
        let mut f = RgbFrame::new(64, 64);
        for i in 0..f.data.len() {
            f.data[i] = (i % 251) as u8;
        }
        // 不应 panic，内部坐标不截断、只模糊交集
        blur_rect(&mut f, Rect::new(50.0, 50.0, 40.0, 40.0), 4);
        blur_rect(&mut f, Rect::new(-30.0, -30.0, 40.0, 40.0), 4);
        blur_rect(&mut f, Rect::new(500.0, 500.0, 40.0, 40.0), 4);
    }
}

/// 圆角矩形有符号距离：负=框内，正=框外，单位像素。
fn rounded_rect_sdf(px: f32, py: f32, rect: Rect, corner: f32) -> f32 {
    let (cx, cy) = rect.center();
    let hx = (rect.w / 2.0).max(0.0);
    let hy = (rect.h / 2.0).max(0.0);
    let r = corner.clamp(0.0, hx.min(hy));
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ax = qx.max(0.0);
    let ay = qy.max(0.0);
    (ax * ax + ay * ay).sqrt() + qx.max(qy).min(0.0) - r
}

/// 带羽化+圆角的区域模糊：alpha 由圆角矩形 SDF 决定，
/// 羽化带以框边为中心向内/外各 feather/2 平滑过渡（feather=0 为硬边，
/// 此时圆角外像素完全不动）。padding 由调用方先 expand。
pub fn blur_rect_styled(frame: &mut RgbFrame, rect: Rect, radius: u32, feather: f32, corner: f32) {
    if feather <= 0.5 && corner <= 0.5 {
        blur_rect(frame, rect, radius);
        return;
    }
    // 模糊源：先在整帧副本上算模糊值（只算需要的带邻域区域）
    let grow = feather.max(0.0) / 2.0 + 1.0;
    let area = rect.expand(grow);
    let Some((x0, y0, x1, y1)) = area.intersect_frame(frame.width, frame.height) else {
        return;
    };
    let orig = frame.data.clone();
    // 在临时帧上对 area 做普通模糊，取模糊像素
    let mut blurred = RgbFrame { width: frame.width, height: frame.height, data: orig.clone() };
    blur_rect(&mut blurred, area, radius);
    let half = (feather.max(0.0) / 2.0).max(0.5);
    for y in y0..y1 {
        for x in x0..x1 {
            let d = rounded_rect_sdf(x as f32 + 0.5, y as f32 + 0.5, rect, corner);
            // d<=-half 全模糊，d>=half 不动，中间 smoothstep
            let t = ((half - d) / (2.0 * half)).clamp(0.0, 1.0);
            let alpha = t * t * (3.0 - 2.0 * t);
            if alpha <= 0.0 {
                continue;
            }
            let i = ((y as usize * frame.width as usize) + x as usize) * 3;
            for c in 0..3 {
                let o = orig[i + c] as f32;
                let b = blurred.data[i + c] as f32;
                frame.data[i + c] = (o + (b - o) * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// 一组框按样式模糊（边距/强度/羽化/圆角）。
pub fn blur_rects_styled(
    frame: &mut RgbFrame,
    rects: &[Rect],
    padding: f32,
    radius: u32,
    feather: f32,
    corner: f32,
) {
    for r in rects {
        blur_rect_styled(frame, r.expand(padding), radius, feather, corner);
    }
}

#[cfg(test)]
mod styled_tests {
    use super::*;

    fn checker() -> RgbFrame {
        let mut f = RgbFrame::new(120, 120);
        for y in 0..120usize {
            for x in 0..120usize {
                let v = if (x / 4 + y / 4) % 2 == 0 { 0 } else { 255 };
                let i = (y * 120 + x) * 3;
                f.data[i] = v;
                f.data[i + 1] = v;
                f.data[i + 2] = v;
            }
        }
        f
    }

    #[test]
    fn corner_keeps_corner_pixels() {
        let mut f = checker();
        let before = f.data.clone();
        // 大圆角：框角像素不应被模糊改动，框中心应被抹平
        blur_rect_styled(&mut f, Rect::new(20.0, 20.0, 80.0, 80.0), 6, 0.0, 40.0);
        assert_eq!(f.data[(22 * 120 + 22) * 3], before[(22 * 120 + 22) * 3]);
        let center = f.data[(60 * 120 + 60) * 3];
        assert!(center > 60 && center < 195, "center={center}");
    }

    #[test]
    fn feather_smooths_edge() {
        let mut hard = checker();
        blur_rect_styled(&mut hard, Rect::new(20.0, 20.0, 80.0, 80.0), 6, 0.0, 0.0);
        let mut soft = checker();
        let orig = soft.data.clone();
        blur_rect_styled(&mut soft, Rect::new(20.0, 20.0, 80.0, 80.0), 6, 20.0, 0.0);
        // 羽化时框边外侧像素被部分混合（与原图不同），硬边时完全不动
        let i = (60 * 120 + 16) * 3;
        assert_eq!(hard.data[i], orig[i]);
        assert_ne!(soft.data[i], orig[i]);
        // 远处像素不动
        assert_eq!(soft.data[(5 * 120 + 5) * 3], orig[(5 * 120 + 5) * 3]);
    }
}
