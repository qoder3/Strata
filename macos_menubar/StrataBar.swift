import Cocoa
import Darwin
import Foundation

// StrataBar — Lightweight native macOS menu bar controller for Strata-Metal.
// Zero third-party dependencies, LSUIElement=true, zero-subprocess steady-state polling.

private struct ServerProcessInfo {
    var wrapperPid: Int32 = 0
    var enginePid: Int32 = 0
    var rssBytes: UInt64 = 0
    var configPath: String = ""
    var binaryTag: String = ""
    var isRunning: Bool { wrapperPid > 0 || enginePid > 0 }
}

private struct LiveMetrics {
    var healthy: Bool = false
    var modelName: String = ""
    var loopPasses: Int = 0
    var maxContext: Int = 0
    var state: String = ""        // "idle", "generating", "prefilling", ...
    var tokS: Double = 0
    var tokSMean: Double = 0
    var lastTokS: Double = 0
    var promptTokens: Int = 0
    var generated: Int = 0
    var queued: Int = 0
}

private struct ConfigEntry {
    let path: String
    let name: String
    let buildTag: String
    let logPath: String
    let cwdPath: String
    let port: Int
    let isPrimary: Bool
}

private enum TransitionState: Equatable {
    case none
    case starting
    case stopping
    case restarting
}

final class StrataBarApp: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private let menu = NSMenu()
    private let bgQueue = DispatchQueue(label: "com.strata.menubar.bg", qos: .utility)
    private lazy var urlSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1.2
        cfg.timeoutIntervalForResource = 1.5
        cfg.httpMaximumConnectionsPerHost = 2
        return URLSession(configuration: cfg)
    }()

    private var pollTimer: Timer?
    private var isPolling = false

    private var repoRoot: String = ""
    private var selectedPort: Int = 10101
    private var selectedConfigPath: String = ""
    private var compactBar: Bool = false
    private var lastError: String = ""
    private var transition: TransitionState = .none

    private var procInfo = ServerProcessInfo()
    private var metrics = LiveMetrics()
    private var discoveredConfigs: [ConfigEntry] = []

    private let defaults = UserDefaults.standard
    private let kPortKey = "StrataBar.Port"
    private let kConfigKey = "StrataBar.SelectedConfig"
    private let kCompactKey = "StrataBar.CompactBar"
    private let launchAgentLabel = "com.strata.menubar"

    func applicationDidFinishLaunching(_ notification: Notification) {
        if let bid = Bundle.main.bundleIdentifier {
            let others = NSRunningApplication.runningApplications(withBundleIdentifier: bid)
                .filter { $0 != NSRunningApplication.current }
            if !others.isEmpty {
                NSApp.terminate(nil)
                return
            }
        }

        repoRoot = resolveRepoRoot()
        let savedPort = defaults.integer(forKey: kPortKey)
        selectedPort = savedPort > 0 ? savedPort : 10101
        compactBar = defaults.bool(forKey: kCompactKey)
        selectedConfigPath = defaults.string(forKey: kConfigKey) ?? ""

        discoveredConfigs = scanConfigs()
        if selectedConfigPath.isEmpty || !FileManager.default.fileExists(atPath: selectedConfigPath) {
            if let first = discoveredConfigs.first {
                selectedConfigPath = first.path
            }
        }

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        menu.delegate = self
        menu.autoenablesItems = false
        statusItem.menu = menu

        updateStatusButton()
        rebuildMenu()

        refreshNow(forceProcessScan: true)
        scheduleTimer(interval: 3.0)
    }

    func applicationWillTerminate(_ notification: Notification) {
        pollTimer?.invalidate()
        urlSession.invalidateAndCancel()
    }

    // MARK: - Path & Config Discovery

    private func resolveRepoRoot() -> String {
        if let infoRoot = Bundle.main.infoDictionary?["StrataRepoRoot"] as? String,
           !infoRoot.isEmpty,
           FileManager.default.fileExists(atPath: infoRoot) {
            return infoRoot
        }
        let bundleURL = Bundle.main.bundleURL
        let parent = bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: parent.appendingPathComponent("terminal").path) {
            return parent.path
        }
        return FileManager.default.currentDirectoryPath
    }

    private func configSearchDirs() -> [String] {
        let fm = FileManager.default
        let rootURL = URL(fileURLWithPath: repoRoot)
        let candidates = [
            rootURL.deletingLastPathComponent()
                .appendingPathComponent("strata-qwen4-gsq-iq3xxs/configs").path,
            rootURL.appendingPathComponent("models/qwen4-gsq-iq3xxs/configs").path,
        ]
        var out: [String] = []
        for dir in candidates {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: dir, isDirectory: &isDir), isDir.boolValue, !out.contains(dir) {
                out.append(dir)
            }
        }
        return out
    }

    private func parseConfigEntry(path: String) -> ConfigEntry? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: path),
              let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let exe = obj["exe"] as? String else {
            return nil
        }
        let name = URL(fileURLWithPath: path).lastPathComponent
        let buildTag = extractBuildTag(fromExe: exe)
        let logPath = (obj["log"] as? String) ?? ""
        let cwdPath = (obj["cwd"] as? String) ?? repoRoot
        let port = (obj["port"] as? Int) ?? 10101
        let lower = name.lowercased()
        let isPrimary = lower.hasPrefix("gsq-phase")
            || lower == "config-t3.json"
            || lower == "config-t2.json"
            || lower == "config-t1.json"
            || lower == "gsq-iq3xxs-resident-looped-t3-cvec.json"
            || lower == "gsq-iq3xxs-resident-t1-cvec.json"
        return ConfigEntry(
            path: path,
            name: name,
            buildTag: buildTag,
            logPath: logPath,
            cwdPath: cwdPath,
            port: port,
            isPrimary: isPrimary
        )
    }

    private func extractBuildTag(fromExe exe: String) -> String {
        let url = URL(fileURLWithPath: exe)
        let parent = url.deletingLastPathComponent().lastPathComponent
        if parent.hasPrefix("202") || parent.contains("phase") || parent.hasPrefix("build-") {
            if let idx = parent.firstIndex(of: "-") {
                let tail = String(parent[parent.index(after: idx)...])
                if !tail.isEmpty { return tail }
            }
            return parent
        }
        return url.lastPathComponent
    }

    private func scanConfigs() -> [ConfigEntry] {
        let fm = FileManager.default
        var entries: [ConfigEntry] = []
        var seen = Set<String>()

        for dir in configSearchDirs() {
            guard let items = try? fm.contentsOfDirectory(atPath: dir) else { continue }
            for item in items where item.hasSuffix(".json") && !item.contains(".bak") {
                let full = URL(fileURLWithPath: dir).appendingPathComponent(item).standardizedFileURL.path
                if seen.contains(full) { continue }
                if let entry = parseConfigEntry(path: full) {
                    seen.insert(full)
                    entries.append(entry)
                }
            }
        }

        if !selectedConfigPath.isEmpty && !seen.contains(selectedConfigPath),
           let custom = parseConfigEntry(path: selectedConfigPath) {
            entries.insert(custom, at: 0)
        }

        entries.sort { a, b in
            let ra = priorityRank(a.name)
            let rb = priorityRank(b.name)
            if ra != rb { return ra < rb }
            return a.name.localizedStandardCompare(b.name) == .orderedDescending
        }
        return entries
    }

    private func priorityRank(_ name: String) -> Int {
        switch name {
        case "gsq-phase4.json": return 0
        case "gsq-phase3.json": return 1
        case "gsq-iq3xxs-resident-looped-t3-cvec.json": return 2
        case "gsq-iq3xxs-resident-t1-cvec.json": return 3
        case "config-t3.json": return 4
        case "config-t1.json": return 5
        default:
            if name.hasPrefix("gsq-phase") { return 1 }
            return 10
        }
    }

    private func findPythonExecutable() -> String {
        let fm = FileManager.default
        let rootURL = URL(fileURLWithPath: repoRoot)
        let candidates = [
            rootURL.appendingPathComponent(".venv/bin/python").path,
            rootURL.deletingLastPathComponent().appendingPathComponent(".venv/bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/bin/python3",
        ]
        for c in candidates where fm.isExecutableFile(atPath: c) {
            return c
        }
        return "/usr/bin/python3"
    }

    // MARK: - Zero-Subprocess Steady-State Polling

    private func scheduleTimer(interval: TimeInterval) {
        pollTimer?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            self?.refreshNow(forceProcessScan: false)
        }
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    private func pidAlive(_ pid: Int32) -> Bool {
        pid > 0 && (kill(pid, 0) == 0 || errno == EPERM)
    }

    private func pidResidentBytes(_ pid: Int32) -> UInt64 {
        guard pid > 0 else { return 0 }
        var info = rusage_info_v2()
        let rc = withUnsafeMutablePointer(to: &info) { ptr -> Int32 in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rptr in
                proc_pid_rusage(pid, RUSAGE_INFO_V2, rptr)
            }
        }
        if rc == 0 {
            return info.ri_resident_size > 0 ? info.ri_resident_size : info.ri_phys_footprint
        }
        return 0
    }

    private func refreshNow(forceProcessScan: Bool) {
        if isPolling { return }
        isPolling = true
        let port = selectedPort
        let root = repoRoot
        let cachedProc = procInfo

        bgQueue.async { [weak self] in
            guard let self = self else { return }

            // 1. Lightweight single HTTP GET /metrics (falls back to /health). Zero subprocesses.
            let met = self.fetchLiveMetrics(port: port)

            // 2. Only scan `ps` when forced, when HTTP became healthy without cached PIDs,
            //    or when cached PIDs exited. Otherwise read RSS directly via proc_pid_rusage!
            var proc = cachedProc
            let cachedAlive = self.pidAlive(proc.wrapperPid) && (proc.enginePid == 0 || self.pidAlive(proc.enginePid))
            let needsScan = forceProcessScan
                || (met.healthy && (!cachedAlive || proc.enginePid == 0))
                || (!met.healthy && proc.isRunning && !cachedAlive)

            if needsScan {
                proc = self.inspectProcesses(port: port, repoRoot: root)
            } else if proc.isRunning && cachedAlive {
                proc.rssBytes = self.pidResidentBytes(proc.wrapperPid) + self.pidResidentBytes(proc.enginePid)
            } else if !cachedAlive {
                proc = ServerProcessInfo()
            }

            DispatchQueue.main.async {
                self.procInfo = proc
                self.metrics = met
                if self.transition == .starting && met.healthy {
                    self.transition = .none
                    self.lastError = ""
                } else if self.transition == .stopping && !proc.isRunning {
                    self.transition = .none
                }
                if self.selectedConfigPath.isEmpty && !proc.configPath.isEmpty {
                    self.selectedConfigPath = proc.configPath
                }
                self.updateStatusButton()
                self.isPolling = false
            }
        }
    }

    private func runCapture(_ executable: String, _ args: [String]) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: executable)
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
        } catch {
            return ""
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(data: data, encoding: .utf8) ?? ""
    }

    private func inspectProcesses(port: Int, repoRoot: String) -> ServerProcessInfo {
        var info = ServerProcessInfo()
        let psOut = runCapture("/bin/ps", ["-ax", "-ww", "-o", "pid=,ppid=,rss=,args="])
        struct PsRow {
            let pid: Int32
            let ppid: Int32
            let rssKB: UInt64
            let args: String
        }
        var rows: [PsRow] = []
        for line in psOut.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let parts = trimmed.split(maxSplits: 3, omittingEmptySubsequences: true, whereSeparator: { $0 == " " || $0 == "\t" })
            guard parts.count == 4,
                  let pid = Int32(parts[0]),
                  let ppid = Int32(parts[1]),
                  let rss = UInt64(parts[2]) else { continue }
            rows.append(PsRow(pid: pid, ppid: ppid, rssKB: rss, args: String(parts[3])))
        }

        let portNeedle = "--port \(port)"
        let wrapperRow = rows.first(where: { $0.args.contains("serve.server") && $0.args.contains(portNeedle) })
            ?? rows.first(where: { $0.args.contains("serve.server") && port == 10101 && !$0.args.contains("--port ") })

        if let w = wrapperRow {
            info.wrapperPid = w.pid
            info.rssBytes = w.rssKB * 1024
            info.configPath = extractConfigArg(fromArgs: w.args, repoRoot: repoRoot)

            if let eng = rows.first(where: { $0.ppid == w.pid && $0.args.contains("--serve") }) {
                info.enginePid = eng.pid
                let sysRss = pidResidentBytes(eng.pid)
                info.rssBytes += (sysRss > 0 ? sysRss : eng.rssKB * 1024)
                let binPath = eng.args.split(maxSplits: 1, whereSeparator: { $0 == " " }).first.map(String.init) ?? ""
                info.binaryTag = extractBuildTag(fromExe: binPath)
            }
        }
        return info
    }

    private func extractConfigArg(fromArgs args: String, repoRoot: String) -> String {
        let tokens = args.split(whereSeparator: { $0 == " " }).map(String.init)
        guard let idx = tokens.firstIndex(of: "--config"), idx + 1 < tokens.count else {
            return ""
        }
        let raw = tokens[idx + 1]
        if raw.hasPrefix("/") {
            return URL(fileURLWithPath: raw).standardizedFileURL.path
        }
        return URL(fileURLWithPath: repoRoot).appendingPathComponent(raw).standardizedFileURL.path
    }

    private func fetchLiveMetrics(port: Int) -> LiveMetrics {
        var m = LiveMetrics()

        func syncGET(_ path: String) -> [String: Any]? {
            guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return nil }
            let sem = DispatchSemaphore(value: 0)
            var result: [String: Any]?
            urlSession.dataTask(with: url) { data, resp, _ in
                if let http = resp as? HTTPURLResponse, http.statusCode == 200,
                   let data = data,
                   let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                    result = json
                }
                sem.signal()
            }.resume()
            _ = sem.wait(timeout: .now() + 1.5)
            return result
        }

        if let met = syncGET("/metrics") {
            m.healthy = true
            if let eng = met["engine"] as? [String: Any] {
                if let model = eng["model"] as? String, !model.isEmpty { m.modelName = model }
                m.loopPasses = (eng["loop_passes"] as? Int) ?? 0
                if let mc = eng["max_context"] as? Int { m.maxContext = mc }
            }
            if let live = met["live"] as? [String: Any] {
                m.state = (live["state"] as? String) ?? "idle"
                m.tokS = (live["tok_s"] as? Double) ?? 0
                m.tokSMean = (live["tok_s_mean"] as? Double) ?? 0
                m.promptTokens = (live["prompt_tokens"] as? Int) ?? 0
                m.generated = (live["generated"] as? Int) ?? 0
                m.queued = (live["queued"] as? Int) ?? 0
            }
            if let reqs = met["requests"] as? [[String: Any]], let first = reqs.first {
                m.lastTokS = (first["decode_tok_s"] as? Double) ?? 0
            }
            return m
        }

        if let h = syncGET("/health"), (h["status"] as? String) == "ok" {
            m.healthy = true
            m.modelName = (h["model"] as? String) ?? ""
            m.maxContext = (h["max_context"] as? Int) ?? 0
        }
        return m
    }

    // MARK: - Status Bar UI

    private func makeTemplateSymbol() -> NSImage? {
        guard let sym = NSImage(systemSymbolName: "square.3.layers.3d", accessibilityDescription: "Strata") else {
            return nil
        }
        let cfg = NSImage.SymbolConfiguration(pointSize: 13.5, weight: .medium)
        let img = sym.withSymbolConfiguration(cfg) ?? sym
        img.isTemplate = true
        return img
    }

    private func formatGB(_ bytes: UInt64) -> String {
        let gb = Double(bytes) / 1_073_741_824.0
        return String(format: "%.1f GB", gb)
    }

    private func formatK(_ tokens: Int) -> String {
        if tokens >= 1000 {
            return String(format: "%.0fK", Double(tokens) / 1000.0)
        }
        return "\(tokens)"
    }

    private func updateStatusButton() {
        guard let button = statusItem.button else { return }

        let dotChar: String
        let dotColor: NSColor
        var suffix = ""
        let isBusy = (metrics.state == "generating" || metrics.state == "prefilling")

        if transition != .none || (procInfo.isRunning && !metrics.healthy) {
            dotChar = " ◐"
            dotColor = NSColor.systemOrange
            switch transition {
            case .stopping: suffix = compactBar ? "" : " Stopping…"
            case .restarting: suffix = compactBar ? "" : " Restarting…"
            default: suffix = compactBar ? "" : " Loading…"
            }
        } else if metrics.healthy {
            dotChar = " ●"
            dotColor = isBusy ? NSColor.systemTeal : NSColor.systemGreen
            if !compactBar {
                let ram = procInfo.rssBytes > 0 ? formatGB(procInfo.rssBytes) : ""
                if metrics.state == "generating" && (metrics.tokSMean > 0 || metrics.tokS > 0) {
                    let tps = metrics.tokS > 0 ? metrics.tokS : metrics.tokSMean
                    suffix = String(format: " %.0f t/s · %@", tps, ram)
                } else if metrics.state == "prefilling" {
                    suffix = " Prefill \(formatK(metrics.promptTokens)) · \(ram)"
                } else if !ram.isEmpty {
                    suffix = " \(ram)"
                } else {
                    suffix = " On"
                }
            }
        } else {
            dotChar = " ○"
            dotColor = NSColor.secondaryLabelColor
            suffix = compactBar ? "" : " Off"
        }

        button.image = makeTemplateSymbol()
        button.imagePosition = .imageLeading

        let dotFont = NSFont.systemFont(ofSize: 10.5, weight: .bold)
        let textFont = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        let attr = NSMutableAttributedString(
            string: dotChar,
            attributes: [.font: dotFont, .foregroundColor: dotColor, .baselineOffset: 0.5]
        )
        if !suffix.isEmpty {
            attr.append(NSAttributedString(
                string: suffix,
                attributes: [.font: textFont]
            ))
        }
        button.attributedTitle = attr

        let tag = procInfo.binaryTag.isEmpty ? "" : " (\(procInfo.binaryTag))"
        let stateLabel = metrics.healthy ? "Running\(tag)" : (procInfo.isRunning ? "Loading" : "Stopped")
        button.toolTip = "Strata-Metal · \(stateLabel) · http://127.0.0.1:\(selectedPort)/v1"
    }

    // MARK: - Menu Construction

    func menuWillOpen(_ menu: NSMenu) {
        discoveredConfigs = scanConfigs()
        rebuildMenu()
        refreshNow(forceProcessScan: true)
    }

    private func addInfoLine(_ text: String, bold: Bool = false) {
        let item = NSMenuItem(title: text, action: nil, keyEquivalent: "")
        item.isEnabled = false
        let font = bold
            ? NSFont.systemFont(ofSize: 12.5, weight: .semibold)
            : NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .regular)
        item.attributedTitle = NSAttributedString(
            string: text,
            attributes: [.font: font, .foregroundColor: bold ? NSColor.labelColor : NSColor.secondaryLabelColor]
        )
        menu.addItem(item)
    }

    private func rebuildMenu() {
        menu.removeAllItems()

        if transition != .none {
            let label: String
            switch transition {
            case .starting: label = "◐ Starting Strata-Metal…"
            case .stopping: label = "◐ Stopping Strata-Metal…"
            case .restarting: label = "◐ Restarting Strata-Metal…"
            case .none: label = ""
            }
            addInfoLine(label, bold: true)
        } else if metrics.healthy {
            let tag = procInfo.binaryTag.isEmpty ? "" : " · \(procInfo.binaryTag)"
            let pidStr = procInfo.enginePid > 0 ? " (PID \(procInfo.enginePid))" : ""
            addInfoLine("● Running\(tag)\(pidStr)", bold: true)

            var modelLine = metrics.modelName.isEmpty ? "Strata-Metal" : metrics.modelName
            if metrics.loopPasses > 1 { modelLine += " · T=\(metrics.loopPasses)" }
            if metrics.maxContext > 0 { modelLine += " · \(formatK(metrics.maxContext))" }
            addInfoLine(modelLine)

            var statParts: [String] = []
            if metrics.state == "generating" {
                statParts.append(String(format: "Generating %.1f tok/s", metrics.tokSMean > 0 ? metrics.tokSMean : metrics.tokS))
                if metrics.promptTokens > 0 { statParts.append("\(formatK(metrics.promptTokens)) ctx") }
            } else if metrics.state == "prefilling" {
                statParts.append("Prefilling \(formatK(metrics.promptTokens))")
            } else {
                statParts.append("Idle")
                if metrics.lastTokS > 0 {
                    statParts.append(String(format: "Last %.1f tok/s", metrics.lastTokS))
                }
            }
            if procInfo.rssBytes > 0 {
                statParts.append("\(formatGB(procInfo.rssBytes)) RSS")
            }
            addInfoLine(statParts.joined(separator: " · "))
        } else if procInfo.isRunning {
            addInfoLine("◐ Loading Metal Engine… (PID \(procInfo.wrapperPid))", bold: true)
            if procInfo.rssBytes > 0 { addInfoLine("Memory: \(formatGB(procInfo.rssBytes)) RSS") }
        } else {
            addInfoLine("○ Server Stopped", bold: true)
            if !lastError.isEmpty {
                addInfoLine("Last error: \(lastError)")
            }
        }

        menu.addItem(.separator())

        let busyTransition = (transition != .none)
        if !procInfo.isRunning && !metrics.healthy {
            let startItem = NSMenuItem(title: "Start Server", action: #selector(onStartServer), keyEquivalent: "s")
            startItem.target = self
            startItem.isEnabled = !busyTransition && !selectedConfigPath.isEmpty
            menu.addItem(startItem)
        } else {
            let stopItem = NSMenuItem(title: "Stop Server", action: #selector(onStopServer), keyEquivalent: ".")
            stopItem.target = self
            stopItem.isEnabled = !busyTransition
            menu.addItem(stopItem)

            let runningDiffers = !procInfo.configPath.isEmpty
                && !selectedConfigPath.isEmpty
                && procInfo.configPath != selectedConfigPath
            let restartTitle = runningDiffers
                ? "Switch & Restart (\(URL(fileURLWithPath: selectedConfigPath).lastPathComponent))"
                : "Restart Server"
            let restartItem = NSMenuItem(title: restartTitle, action: #selector(onRestartServer), keyEquivalent: "r")
            restartItem.target = self
            restartItem.isEnabled = !busyTransition && !selectedConfigPath.isEmpty
            menu.addItem(restartItem)
        }

        menu.addItem(.separator())

        let activeName = selectedConfigPath.isEmpty
            ? "None"
            : URL(fileURLWithPath: selectedConfigPath).lastPathComponent
        let configRoot = NSMenuItem(title: "Config: \(activeName)", action: nil, keyEquivalent: "")
        let configSub = NSMenu()
        let primary = discoveredConfigs.filter { $0.isPrimary }
        let others = discoveredConfigs.filter { !$0.isPrimary }

        for entry in (primary.isEmpty ? discoveredConfigs : primary) {
            configSub.addItem(makeConfigMenuItem(entry))
        }
        if !primary.isEmpty && !others.isEmpty {
            configSub.addItem(.separator())
            let moreItem = NSMenuItem(title: "Other Configs (\(others.count))", action: nil, keyEquivalent: "")
            let moreSub = NSMenu()
            for entry in others {
                moreSub.addItem(makeConfigMenuItem(entry))
            }
            moreItem.submenu = moreSub
            configSub.addItem(moreItem)
        }
        configSub.addItem(.separator())
        let browseItem = NSMenuItem(title: "Choose Config File…", action: #selector(onChooseConfigFile), keyEquivalent: "")
        browseItem.target = self
        configSub.addItem(browseItem)
        configRoot.submenu = configSub
        menu.addItem(configRoot)

        let portRoot = NSMenuItem(title: "Port: \(selectedPort)", action: nil, keyEquivalent: "")
        let portSub = NSMenu()
        for p in [10101, 8080, 8000] {
            let pi = NSMenuItem(title: "\(p)", action: #selector(onSelectPresetPort(_:)), keyEquivalent: "")
            pi.target = self
            pi.tag = p
            pi.state = (selectedPort == p) ? .on : .off
            portSub.addItem(pi)
        }
        portSub.addItem(.separator())
        let customPortItem = NSMenuItem(title: "Custom Port…", action: #selector(onCustomPort), keyEquivalent: "")
        customPortItem.target = self
        portSub.addItem(customPortItem)
        portRoot.submenu = portSub
        menu.addItem(portRoot)

        menu.addItem(.separator())

        let uiItem = NSMenuItem(title: "Open Web UI", action: #selector(onOpenWebUI), keyEquivalent: "o")
        uiItem.target = self
        uiItem.isEnabled = metrics.healthy
        menu.addItem(uiItem)

        let copyItem = NSMenuItem(title: "Copy API URL (:\(selectedPort)/v1)", action: #selector(onCopyApiURL), keyEquivalent: "c")
        copyItem.target = self
        menu.addItem(copyItem)

        let logItem = NSMenuItem(title: "Open Server Log", action: #selector(onOpenLog), keyEquivalent: "l")
        logItem.target = self
        menu.addItem(logItem)

        let compactItem = NSMenuItem(title: "Compact Bar (Icon Only)", action: #selector(onToggleCompact), keyEquivalent: "")
        compactItem.target = self
        compactItem.state = compactBar ? .on : .off
        menu.addItem(compactItem)

        let loginItem = NSMenuItem(title: "Launch at Login", action: #selector(onToggleLaunchAtLogin), keyEquivalent: "")
        loginItem.target = self
        loginItem.state = isLaunchAtLoginEnabled() ? .on : .off
        menu.addItem(loginItem)

        menu.addItem(.separator())

        let quitKeep = NSMenuItem(
            title: (procInfo.isRunning || metrics.healthy) ? "Quit Menu Bar (Keep Server)" : "Quit StrataBar",
            action: #selector(onQuitKeepServer),
            keyEquivalent: "q"
        )
        quitKeep.target = self
        menu.addItem(quitKeep)

        if procInfo.isRunning || metrics.healthy {
            let stopQuit = NSMenuItem(title: "Stop Server & Quit", action: #selector(onStopAndQuit), keyEquivalent: "")
            stopQuit.target = self
            stopQuit.isEnabled = !busyTransition
            menu.addItem(stopQuit)
        }
    }

    private func makeConfigMenuItem(_ entry: ConfigEntry) -> NSMenuItem {
        let isRunningThis = !procInfo.configPath.isEmpty && procInfo.configPath == entry.path
        var title = "\(entry.name)  [\(entry.buildTag)]"
        if isRunningThis { title += " • live" }
        let item = NSMenuItem(title: title, action: #selector(onSelectConfig(_:)), keyEquivalent: "")
        item.target = self
        item.representedObject = entry.path
        item.state = (selectedConfigPath == entry.path) ? .on : .off
        return item
    }

    // MARK: - Actions

    private func confirmIfGenerating(actionVerb: String) -> Bool {
        guard metrics.state == "generating" || metrics.state == "prefilling" else {
            return true
        }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "\(actionVerb) active server?"
        alert.informativeText = "The server is currently \(metrics.state) (\(formatK(metrics.promptTokens)) ctx). Interrupting will abort the in-flight response."
        alert.addButton(withTitle: actionVerb)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }

    @objc private func onStartServer() {
        guard !selectedConfigPath.isEmpty else { return }
        startServer(configPath: selectedConfigPath, port: selectedPort)
    }

    @objc private func onStopServer() {
        guard confirmIfGenerating(actionVerb: "Stop") else { return }
        stopServer(then: nil)
    }

    @objc private func onRestartServer() {
        guard confirmIfGenerating(actionVerb: "Restart") else { return }
        let cfg = selectedConfigPath
        let port = selectedPort
        transition = .restarting
        updateStatusButton()
        rebuildMenu()
        stopServer { [weak self] in
            self?.startServer(configPath: cfg, port: port)
        }
    }

    @objc private func onSelectConfig(_ sender: NSMenuItem) {
        guard let path = sender.representedObject as? String else { return }
        selectedConfigPath = path
        defaults.set(path, forKey: kConfigKey)

        if (procInfo.isRunning || metrics.healthy) && procInfo.configPath != path {
            NSApp.activate(ignoringOtherApps: true)
            let name = URL(fileURLWithPath: path).lastPathComponent
            let alert = NSAlert()
            alert.alertStyle = .informational
            alert.messageText = "Switch server to \(name)?"
            if metrics.state == "generating" || metrics.state == "prefilling" {
                alert.informativeText = "Note: the server is currently \(metrics.state) (\(formatK(metrics.promptTokens)) ctx)."
            } else {
                alert.informativeText = "Gracefully stop the running server and start \(name) on port \(selectedPort)?"
            }
            alert.addButton(withTitle: "Restart Now")
            alert.addButton(withTitle: "Select Only")
            if alert.runModal() == .alertFirstButtonReturn {
                onRestartServer()
                return
            }
        }
        rebuildMenu()
    }

    @objc private func onChooseConfigFile() {
        NSApp.activate(ignoringOtherApps: true)
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.title = "Choose Strata Server Config (.json)"
        if let firstDir = configSearchDirs().first {
            panel.directoryURL = URL(fileURLWithPath: firstDir)
        }
        if panel.runModal() == .OK, let url = panel.url {
            selectedConfigPath = url.standardizedFileURL.path
            defaults.set(selectedConfigPath, forKey: kConfigKey)
            discoveredConfigs = scanConfigs()
            rebuildMenu()
        }
    }

    @objc private func onSelectPresetPort(_ sender: NSMenuItem) {
        selectedPort = sender.tag
        defaults.set(selectedPort, forKey: kPortKey)
        procInfo = ServerProcessInfo()
        refreshNow(forceProcessScan: true)
    }

    @objc private func onCustomPort() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Server Port"
        alert.informativeText = "Enter TCP port for Strata-Metal (1024–65535):"
        let input = NSTextField(frame: NSRect(x: 0, y: 0, width: 120, height: 24))
        input.stringValue = "\(selectedPort)"
        alert.accessoryView = input
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn,
           let p = Int(input.stringValue.trimmingCharacters(in: .whitespaces)),
           (1024...65535).contains(p) {
            selectedPort = p
            defaults.set(p, forKey: kPortKey)
            procInfo = ServerProcessInfo()
            refreshNow(forceProcessScan: true)
        }
    }

    @objc private func onOpenWebUI() {
        if let url = URL(string: "http://127.0.0.1:\(selectedPort)/") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func onCopyApiURL() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString("http://127.0.0.1:\(selectedPort)/v1", forType: .string)
    }

    @objc private func onOpenLog() {
        let activeCfg = !procInfo.configPath.isEmpty ? procInfo.configPath : selectedConfigPath
        let entry = parseConfigEntry(path: activeCfg)
        let candidates = [
            entry?.logPath ?? "",
            wrapperLogPath(port: selectedPort),
        ]
        for path in candidates where !path.isEmpty && FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.open(URL(fileURLWithPath: path))
            return
        }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "No log file found yet"
        alert.informativeText = candidates.first(where: { !$0.isEmpty }) ?? "Start the server to create logs."
        alert.runModal()
    }

    @objc private func onToggleCompact() {
        compactBar.toggle()
        defaults.set(compactBar, forKey: kCompactKey)
        updateStatusButton()
        rebuildMenu()
    }

    @objc private func onQuitKeepServer() {
        NSApp.terminate(nil)
    }

    @objc private func onStopAndQuit() {
        guard confirmIfGenerating(actionVerb: "Stop & Quit") else { return }
        stopServer {
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
        }
    }

    // MARK: - Start & Stop Engine

    private func wrapperLogPath(port: Int) -> String {
        let logDir = URL(fileURLWithPath: repoRoot).appendingPathComponent("logs").path
        try? FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
        return URL(fileURLWithPath: logDir).appendingPathComponent("stratabar-server-\(port).log").path
    }

    private func readyFilePath(port: Int) -> String {
        let logDir = URL(fileURLWithPath: repoRoot).appendingPathComponent("logs").path
        try? FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
        return URL(fileURLWithPath: logDir).appendingPathComponent("ready-\(port).json").path
    }

    private func startServer(configPath: String, port: Int) {
        guard let entry = parseConfigEntry(path: configPath) else {
            lastError = "Invalid config JSON"
            rebuildMenu()
            return
        }
        let pythonPath = findPythonExecutable()
        let root = repoRoot
        let cwd = FileManager.default.fileExists(atPath: entry.cwdPath) ? entry.cwdPath : root
        let outLog = wrapperLogPath(port: port)
        let readyFile = readyFilePath(port: port)

        if !entry.logPath.isEmpty {
            let dir = URL(fileURLWithPath: entry.logPath).deletingLastPathComponent().path
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        }
        try? FileManager.default.removeItem(atPath: readyFile)

        transition = .starting
        lastError = ""
        updateStatusButton()
        rebuildMenu()

        bgQueue.async { [weak self] in
            guard let self = self else { return }
            let script = """
            export PYTHONPATH="$1/terminal"
            cd "$2" || exit 1
            nohup "$3" -m serve.server --engine strata --config "$4" --host 127.0.0.1 --port "$5" --no-api-key --ready-file "$6" </dev/null >>"$7" 2>&1 &
            """
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.arguments = ["-c", script, "stratabar", root, cwd, pythonPath, configPath, "\(port)", readyFile, outLog]
            do {
                try p.run()
                p.waitUntilExit()
            } catch {
                DispatchQueue.main.async {
                    self.transition = .none
                    self.lastError = error.localizedDescription
                    self.updateStatusButton()
                    self.rebuildMenu()
                }
                return
            }

            let deadline = Date().addingTimeInterval(90)
            var seenRunning = false
            while Date() < deadline {
                Thread.sleep(forTimeInterval: 1.0)
                let proc = self.inspectProcesses(port: port, repoRoot: root)
                if proc.isRunning { seenRunning = true }
                let met = proc.isRunning ? self.fetchLiveMetrics(port: port) : LiveMetrics()
                if met.healthy {
                    DispatchQueue.main.async {
                        self.procInfo = proc
                        self.metrics = met
                        self.transition = .none
                        self.lastError = ""
                        self.updateStatusButton()
                        self.rebuildMenu()
                    }
                    return
                }
                if seenRunning && !proc.isRunning {
                    DispatchQueue.main.async {
                        self.procInfo = proc
                        self.metrics = LiveMetrics()
                        self.transition = .none
                        self.lastError = "Server exited during startup (open log)"
                        self.updateStatusButton()
                        self.rebuildMenu()
                    }
                    return
                }
            }

            DispatchQueue.main.async {
                self.transition = .none
                self.lastError = "Timed out waiting for /health"
                self.updateStatusButton()
                self.rebuildMenu()
            }
        }
    }

    private func stopServer(then completion: (() -> Void)?) {
        let port = selectedPort
        let root = repoRoot
        if transition != .restarting {
            transition = .stopping
        }
        updateStatusButton()
        rebuildMenu()

        bgQueue.async { [weak self] in
            guard let self = self else { return }
            let initial = self.inspectProcesses(port: port, repoRoot: root)
            if initial.wrapperPid > 0 {
                kill(initial.wrapperPid, SIGTERM)
            } else if initial.enginePid > 0 {
                kill(initial.enginePid, SIGTERM)
            }

            for step in 0..<60 {
                Thread.sleep(forTimeInterval: 0.25)
                let wAlive = self.pidAlive(initial.wrapperPid)
                let eAlive = self.pidAlive(initial.enginePid)
                if !wAlive && !eAlive { break }
                if step == 32 && eAlive {
                    kill(initial.enginePid, SIGTERM)
                }
                if step == 58 {
                    if eAlive { kill(initial.enginePid, SIGKILL) }
                    if wAlive { kill(initial.wrapperPid, SIGKILL) }
                }
            }

            let after = self.inspectProcesses(port: port, repoRoot: root)
            DispatchQueue.main.async {
                self.procInfo = after
                self.metrics = LiveMetrics()
                if completion == nil {
                    self.transition = .none
                }
                self.updateStatusButton()
                self.rebuildMenu()
                completion?()
            }
        }
    }

    // MARK: - Launch at Login (User LaunchAgent)

    private var launchAgentURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/\(launchAgentLabel).plist")
    }

    private func isLaunchAtLoginEnabled() -> Bool {
        FileManager.default.fileExists(atPath: launchAgentURL.path)
    }

    @objc private func onToggleLaunchAtLogin() {
        let fm = FileManager.default
        if isLaunchAtLoginEnabled() {
            try? fm.removeItem(at: launchAgentURL)
        } else if let exe = Bundle.main.executablePath {
            let dir = launchAgentURL.deletingLastPathComponent()
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let plist: [String: Any] = [
                "Label": launchAgentLabel,
                "ProgramArguments": [exe],
                "RunAtLoad": true,
                "KeepAlive": false,
            ]
            if let data = try? PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0) {
                try? data.write(to: launchAgentURL)
            }
        }
        rebuildMenu()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = StrataBarApp()
app.delegate = delegate
app.run()
