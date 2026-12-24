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
