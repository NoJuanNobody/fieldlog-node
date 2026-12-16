import Cocoa
import WebKit

final class FloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

final class FieldLogAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private var window: FloatingPanel!
    private var webView: WKWebView!

    private var nodeBin: String {
        if let bundled = Bundle.main.executableURL?
            .deletingLastPathComponent()
            .appendingPathComponent("fieldlog-node").path,
           FileManager.default.isExecutableFile(atPath: bundled) {
            return bundled
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/bin/fieldlog-node").path
    }
    private var dataDir: String {
        if let explicit = ProcessInfo.processInfo.environment["FIELDLOG_DATA_DIR"], !explicit.isEmpty {
            return explicit
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let devData = home.appendingPathComponent("dev/fieldlog-node/data").path
        if FileManager.default.fileExists(atPath: devData) {
            return devData
        }
        return home.appendingPathComponent("Library/Application Support/FieldLog/data").path
    }
    private let serverURL = URL(string: "http://localhost:8787")!

    private let kFloatPrompted = "FieldLogFloatPrompted"
    private let kFloatAllowed = "FieldLogFloatAllowed"
    private let kFloatEnabled = "FieldLogFloatEnabled"

    private var isFloating: Bool {
        get { UserDefaults.standard.bool(forKey: kFloatEnabled) }
        set { UserDefaults.standard.set(newValue, forKey: kFloatEnabled) }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        ensureNodeRunning()
        setupWindow()

        // Ask permission on first launch to float above all other apps
        if !UserDefaults.standard.bool(forKey: kFloatPrompted) {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in
                self?.requestFloatPermission(fromUserToggle: false)
            }
        } else {
            applyFloatingState(isFloating)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    private func setupWindow() {
        let contentRect = NSRect(x: 0, y: 0, width: 420, height: 640)
        window = FloatingPanel(
            contentRect: contentRect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView, .utilityWindow],
            backing: .buffered,
            defer: false
        )
        window.title = ""
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.hidesOnDeactivate = false
        window.isFloatingPanel = true
        window.backgroundColor = NSColor(red: 0.03, green: 0.04, blue: 0.035, alpha: 1.0)
        window.minSize = NSSize(width: 320, height: 420)
        window.center()

        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []
        config.userContentController.add(self, name: "floatToggle")
        config.userContentController.add(self, name: "windowDrag")

        webView = WKWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        window.contentView?.addSubview(webView)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        waitForServerAndLoad()
    }

    private func ensureNodeRunning() {
        if checkServerAlive() { return }

        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/zsh")
        let logFile = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/fieldlog-node.log").path
        let cmd = """
        export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"
        if [ -f "$HOME/.config/fieldlog/env" ]; then
          set -a
          source "$HOME/.config/fieldlog/env"
          set +a
        fi
        mkdir -p "\(dataDir)" "$(dirname "\(logFile)")"
        FIELDLOG_DATA_DIR="${FIELDLOG_DATA_DIR:-\(dataDir)}" FIELDLOG_BIND="${FIELDLOG_BIND:-0.0.0.0:8787}" \
        nohup "\(nodeBin)" >> "\(logFile)" 2>&1 </dev/null &
        """
        task.arguments = ["-c", cmd]
        try? task.run()
    }

    private func checkServerAlive() -> Bool {
        guard let url = URL(string: "http://127.0.0.1:8787/api/node/info") else { return false }
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.4
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                ok = true
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 0.5)
        return ok
    }

    private func waitForServerAndLoad(attempt: Int = 0) {
        if checkServerAlive() || attempt >= 25 {
            webView.load(URLRequest(url: serverURL))
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                self?.waitForServerAndLoad(attempt: attempt + 1)
            }
        }
    }

    private func requestFloatPermission(fromUserToggle: Bool) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "Allow FieldLog to float above all apps?"
        alert.informativeText = "FieldLog can stay visible above every other window and Space while you work. You can toggle floating on or off anytime with the top-left pin button."
        alert.addButton(withTitle: "Allow Floating")
        alert.addButton(withTitle: "Not Now")

        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self = self else { return }
            UserDefaults.standard.set(true, forKey: self.kFloatPrompted)
            if response == .alertFirstButtonReturn {
                UserDefaults.standard.set(true, forKey: self.kFloatAllowed)
                self.isFloating = true
                self.applyFloatingState(true)
            } else {
                if !fromUserToggle {
                    UserDefaults.standard.set(false, forKey: self.kFloatAllowed)
                }
                self.isFloating = false
                self.applyFloatingState(false)
            }
        }
    }

    private func applyFloatingState(_ floating: Bool) {
        if floating {
            window.isFloatingPanel = true
            window.level = .floating
            window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            window.orderFrontRegardless()
        } else {
            window.isFloatingPanel = false
            window.level = .normal
            window.collectionBehavior = []
        }
        syncFloatingStateToWeb()
    }

    private func syncFloatingStateToWeb() {
        let js = "window.__setFloatingState && window.__setFloatingState(\(isFloating ? "true" : "false"));"
        webView?.evaluateJavaScript(js, completionHandler: nil)
    }

    // MARK: - WKScriptMessageHandler
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "windowDrag" {
            if let event = NSApp.currentEvent {
                window.performDrag(with: event)
            }
            return
        }
        guard message.name == "floatToggle" else { return }
        if !UserDefaults.standard.bool(forKey: kFloatAllowed) {
            requestFloatPermission(fromUserToggle: true)
        } else {
            isFloating.toggle()
            applyFloatingState(isFloating)
        }
    }

    // MARK: - WKNavigationDelegate
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        syncFloatingStateToWeb()
    }

    // MARK: - WKUIDelegate (Camera & Microphone capture permission for localhost)
    @available(macOS 12.0, *)
    func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        if origin.host == "localhost" || origin.host == "127.0.0.1" {
            decisionHandler(.grant)
        } else {
            decisionHandler(.prompt)
        }
    }
}

let app = NSApplication.shared
let delegate = FieldLogAppDelegate()
app.delegate = delegate
app.run()
