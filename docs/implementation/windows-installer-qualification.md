# Windows installer lifecycle qualification

Use two disposable Windows x64 standard-user profiles (or clean VM snapshots), one per scenario. Do not run this against an existing ReelForge installation or work directory. The script installs to the default per-user location, edits a file under that installation to test repair, and uninstalls the program. It refuses an elevated token or an existing install, user-data folder, registration or shortcut. Use trusted installer binaries and pass the SHA-256 values from an independent build handoff.

```powershell
# Run as the disposable standard user. Place binaries outside the app/data paths.
$env:REELFORGE_DISPOSABLE_INSTALL_SMOKE = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$common = @{
    Candidate = '<absolute path to candidate setup EXE>'
    CandidateSha256 = '<64 hex characters from the candidate build handoff>'
    CandidateVersion = '0.2.2'
    Evidence = '<absolute path to a new evidence directory>'
}
.\scripts\windows-installer-smoke.ps1 @common -Scenario Fresh

# In a second disposable profile, remake $common with a different Evidence path.
# Set REELFORGE_DISPOSABLE_INSTALL_SMOKE to the second profile's SID.
.\scripts\windows-installer-smoke.ps1 @common -Scenario Upgrade `
    -Previous '<absolute path to previous setup EXE>' `
    -PreviousSha256 '<64 hex characters from the previous build handoff>' `
    -PreviousVersion '0.2.1'
```

- **Fresh:** Check the candidate hash, install per-user, verify registration and shortcuts, start the installed app, check the dashboard and duplicate-launch behavior, stop it through its API, and run the installed CPU inference self-test (YOLO, DeepFilterNet and Ming). Uninstall and verify that a synthetic project survives.
- **Upgrade:** Install the prior version, check its server, and seed a synthetic project. Hold the old EXE open and verify the upgrade is rejected at installer preflight without replacing the old UI, version registration or project. Release the lock, upgrade in place, and verify the new app and unchanged project. Remove the installed HTML and rerun setup to verify repair. Uninstall and check application files, registration, shortcuts and project preservation.

Capture PowerShell output and exit status as well as the Inno Setup and installed desktop logs under `Evidence`. Keep raw logs outside Git; they contain temporary account paths. Delete the disposable profiles or revert the VM snapshots after collecting evidence. A scheduled run requires the test user to have batch logon rights; do not grant these rights to ordinary users just to run the test.

This gate uses silent setup and headless app launch. It verifies the shortcut targets, not an interactive WebView2 launch, visual rendering or console flashes. A clean profile on a developer host is not a clean OS: system dependencies may still be present even with a restricted PATH. The bundled inference test uses local assets and offline flags, not an OS-level network block. It does not cover remote Ming, arbitrary interrupted-upgrade recovery, signing, licensing or other OS builds.

## 0.2.2 qualification record

**PASS — December 26, 2026**, on Windows 11 Pro x64 (build 26300). Fresh and Upgrade both exited 0 under separate disposable standard-user profiles. Git, FFmpeg, ffprobe, Node and uv did not resolve on the test PATH.

| Role | Exact installer | SHA-256 |
| --- | --- | --- |
| Candidate | `ReelForge-Setup-Offline-0.2.2+f41307da0b97.exe` | `c21cd1d10179c53de3ea37c98e05146c6567095df1dabe232d75859a13e9cc9f` |
| Prior | `ReelForge-Setup-Offline-0.2.1+67fee091b488.exe` | `f928273c6fcd0cd80c0b718122da4ca634e6ad5cf02d88767b9b435fe9d53c0f` |

- **Fresh:** Per-user registration, shortcuts, Studio UI, duplicate launch and graceful stop passed. The installed CPU self-test ran YOLO, reduced synthetic noise to an output/input standard-deviation ratio of `0.002164` with DeepFilterNet, and generated `2.0 s` of valid Ming speech. Uninstall removed the installed components and preserved the project fixture.
- **Upgrade:** A locked prior EXE caused setup to exit `7` at preflight without changing the old UI, registration or project. After releasing the lock, upgrade succeeded, setup repaired a deliberately removed UI file, and uninstall preserved the project fixture. The app started and stopped cleanly before the upgrade, after the upgrade and after repair.
- The earlier `0.2.2+14667336c0f0` installer failed installed inference on a PATH without Git. DeepFilterNet used Git for optional log metadata. Commit `f41307da0b97` disabled that probe through its logging options; the table identifies the rebuilt installer that passed.

Local source checks: Ruff and focused mypy passed; pytest reported **1,074 passed, 5 skipped**. [Source CI for the candidate](https://github.com/BonsaiTri/reelforge/actions/runs/52073512982) passed Windows and Linux. The macOS test job failed separately: the runner FFmpeg lacked the `ass` filter, and an encoder unit test expected NVENC rather than the macOS fallback. No installer was tagged or published.
