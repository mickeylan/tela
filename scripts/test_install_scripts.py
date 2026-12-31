#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL_PS1 = ROOT / "install.ps1"
INSTALL_SH = ROOT / "install.sh"

CLASSIC_CU128_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 570.124.06             Driver Version: 570.124.06     CUDA Version: 12.8     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)

CLASSIC_CU132_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)

UMD_CU135_BANNER = (
    "Tue Dec 22 10:07:34 2026\n"
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |\n"
    "+-----------------------------------------+------------------------+----------------------+\n"
)

UMD_CU129_BANNER = (
    "+-----------------------------------------------------------------------------------------+\n"
    "| NVIDIA-SMI 580.10                 KMD Version: 580.10        CUDA UMD Version: 12.9     |\n"
    "+-----------------------------------------------------------------------------------------+\n"
)


class InstallScriptCudaDetectionTests(unittest.TestCase):
    def test_install_ps1_regex_matches_classic_and_umd_banners(self) -> None:
        text = INSTALL_PS1.read_text(encoding="utf-8")
        m = re.search(r"\$SmiOut\s+-match\s+'([^']+)'", text)
        self.assertIsNotNone(m, "install.ps1 must match $SmiOut against a single-quoted regex")
        pattern = re.compile(m.group(1))

        cases = [
            (CLASSIC_CU128_BANNER, ("12", "8")),
            (CLASSIC_CU132_BANNER, ("13", "2")),
            (UMD_CU135_BANNER, ("13", "5")),
            (UMD_CU129_BANNER, ("12", "9")),
            ("No GPU banner here\n", None),
        ]
        for banner, expected in cases:
            hit = pattern.search(banner)
            if expected is None:
                self.assertIsNone(hit)
            else:
                self.assertIsNotNone(hit, f"failed to match banner: {banner!r}")
                self.assertEqual((hit.group(1), hit.group(2)), expected)

    @unittest.skipIf(os.name == "nt", "POSIX /bin/sh test runs on Unix")
    def test_install_sh_detect_driver_cuda_matches_classic_and_umd_banners(self) -> None:
        script = INSTALL_SH.read_text(encoding="utf-8")
        fn_match = re.search(r"detect_driver_cuda\(\)\s*\{.*?\n\}", script, re.DOTALL)
        self.assertIsNotNone(fn_match, "detect_driver_cuda() not found in install.sh")
        fn_src = fn_match.group(0)

        cases = [
            (CLASSIC_CU128_BANNER, 0, "12.8"),
            (CLASSIC_CU132_BANNER, 0, "13.2"),
            (UMD_CU135_BANNER, 0, "13.5"),
            (UMD_CU129_BANNER, 0, "12.9"),
            ("No GPU banner here\n", 1, ""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fake_smi = Path(tmp) / "nvidia-smi"
            env = dict(os.environ)
            env["PATH"] = f"{tmp}:{env.get('PATH', '')}"
            for banner, expected_rc, expected_ver in cases:
                fake_smi.write_text(f"#!/bin/sh\ncat <<'EOF'\n{banner}EOF\n", encoding="utf-8")
                fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)
                proc = subprocess.run(
                    ["/bin/sh", "-c", f"{fn_src}\ndetect_driver_cuda\n"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, expected_rc, proc.stderr)
                self.assertEqual(proc.stdout.strip(), expected_ver)


class InstallScriptIntegrityTests(unittest.TestCase):
    def check_installer(self, powershell: str | None = None) -> None:
        asset = "tela-windows-x86_64-cu128.zip" if powershell else "tela-linux-x86_64-cu128.tar.gz"
        digest = hashlib.sha256(b"offline archive fixture").hexdigest()
        entry = f"{digest}  {asset}\n"
        cases = {
            "valid": (entry, True),
            "binary": (f"{digest.upper()} *{asset}\n", True),
            "multiple-assets": (entry + f"{'0' * 64}  other-asset\n", True),
            "missing": (f"{digest}  other-asset\n", False),
            "suffix": (f"{digest}  prefix-{asset}\n", False),
            "duplicate": (entry + entry, False),
            "malformed": (f"not-a-sha256  {asset}\n", False),
            "mismatch": (f"{'0' * 64}  {asset}\n", False),
            "unavailable": ("", False),
        }
        with tempfile.TemporaryDirectory(prefix="tela-installer-") as tmp:
            root = Path(tmp)
            (root / "archive").write_bytes(b"offline archive fixture")
            install = root / "installed"
            (install / "bin").mkdir(parents=True)
            old = install / "bin" / ("tela.exe" if powershell else "tela")
            env = dict(os.environ, TELA_VERSION="vtest", TELA_CUDA="cu128")

            def native_path(path: Path) -> str:
                if powershell and os.name != "nt" and shutil.which("cygpath"):
                    return subprocess.check_output(["cygpath", "-w", str(path)], text=True).strip()
                return str(path)

            env.update(TELA_INSTALL_DIR=native_path(install), FIXTURE_ROOT=native_path(root))
            for name, (manifest, accepted) in cases.items():
                with self.subTest(installer="ps1" if powershell else "sh", case=name):
                    old.write_bytes(b"existing installation")
                    (root / "SHA256SUMS.txt").write_text(manifest, encoding="ascii")
                    env["FIXTURE_UNAVAILABLE"] = "1" if name == "unavailable" else "0"
                    if powershell:
                        env["PROCESSOR_ARCHITECTURE"] = "AMD64"
                        env["PROCESSOR_ARCHITEW6432"] = "AMD64"
                        script = r'''
function Invoke-WebRequest {
    param($Uri, $OutFile, [switch]$UseBasicParsing)
    if ($Uri.EndsWith('/SHA256SUMS.txt')) {
        if ($env:FIXTURE_UNAVAILABLE -eq '1') { throw 'offline: manifest unavailable' }
        Copy-Item (Join-Path $env:FIXTURE_ROOT 'SHA256SUMS.txt') $OutFile
    } else { Copy-Item (Join-Path $env:FIXTURE_ROOT 'archive') $OutFile }
}
function Expand-Archive { throw 'TEST_EXTRACTION_REACHED' }
& $env:FIXTURE_INSTALLER
'''
                        env["FIXTURE_INSTALLER"] = native_path(INSTALL_PS1)
                        cmd = [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script]
                    else:
                        script = r'''
uname() { case "$1" in -s) echo Linux ;; -m) echo x86_64 ;; esac; }
curl() {
    url= out=
    while [ "$#" -gt 0 ]; do
        case "$1" in
            -o) out="$2"; shift 2 ;;
            https://*) url="$1"; shift ;;
            *) shift ;;
        esac
    done
    case "$url" in
        */SHA256SUMS.txt)
            [ "$FIXTURE_UNAVAILABLE" = 0 ] || return 22
            cp "$FIXTURE_ROOT/SHA256SUMS.txt" "$out" ;;
        *) cp "$FIXTURE_ROOT/archive" "$out" ;;
    esac
}
tar() { echo TEST_EXTRACTION_REACHED; exit 19; }
installer=$1
shift
. "$installer"
'''
                        cmd = ["/bin/sh", "-c", script, "installer-test", str(INSTALL_SH)]
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=30)
                    output = proc.stdout + proc.stderr
                    self.assertEqual("TEST_EXTRACTION_REACHED" in output, accepted, output)
                    self.assertNotEqual(proc.returncode, 0, output)
                    if not accepted:
                        self.assertTrue(old.exists(), output)
                        self.assertEqual(old.read_bytes(), b"existing installation", output)

    @unittest.skipIf(os.name == "nt", "POSIX installer runs on Unix")
    def test_install_sh_checks_integrity_before_extraction(self) -> None:
        self.check_installer()

    @unittest.skipUnless(shutil.which("powershell") or shutil.which("pwsh"), "PowerShell unavailable")
    def test_install_ps1_checks_integrity_before_extraction(self) -> None:
        self.check_installer(shutil.which("powershell") or shutil.which("pwsh"))


if __name__ == "__main__":
    unittest.main()
