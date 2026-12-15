"""可选的浏览器集成测试，需要安装 Playwright 与 Chromium。"""
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ROOT, ZH, normalize, read_batch
from predict import load_net


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model, _ = load_net(ROOT/'checkpoints/best.pt')
    raw, labels = read_batch('test_batch')
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=os.getenv('CHROMIUM') or shutil.which('chromium'))
        page = browser.new_page(offline=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.set_content((ROOT/'demo/classify.html').read_text(encoding='utf-8'))
        assert not errors, errors
        ids = page.evaluate('data.samples.map(group => group[0][0])')
        probs = model(normalize(raw[ids])).softmax(1)
        js = torch.tensor(page.evaluate('data.samples.map(group => predict(decode(group[0][1])))'))
        diff = (js - probs).abs().max().item()
        assert diff < .0001, diff
        for i in range(10):
            page.locator('#groups button').nth(i).click()
            assert labels[ids[i]] == i
            assert page.inner_text('#decision') == ZH[probs[i].argmax()]
        page.click('#next')
        assert page.evaluate('num===1')
        path = Path(tmp)/'sample.png'
        Image.fromarray(raw[ids[0]].permute(1,2,0).numpy()).save(path)
        page.set_input_files('#file', path)
        page.wait_for_function("document.getElementById('verdict').textContent==='自选图片'", timeout=5000)
        assert page.inner_text('#decision') == ZH[probs[0].argmax()]
        for w in (320, 390, 720, 1280):
            page.set_viewport_size(dict(width=w, height=800))
            assert page.evaluate('document.body.scrollWidth<=innerWidth'), w
        assert not errors, errors
        print(f'浏览器断网推理通过，10 张样本最大概率差 {diff:.3g}')
        browser.close()


if __name__ == '__main__':
    run()
