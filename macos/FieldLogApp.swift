import Cocoa
import WebKit

final class FloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

final class FieldLogAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private var statusItem: NSStatusItem!
    private var window: FloatingPanel!
    private var splitView: NSSplitView!
    private var cameraWebView: WKWebView!
    private var sidekickContainer: NSView!
    private var sidekickWebView: WKWebView!

    private var sidekickToggleBtn: NSButton!
    private var sidekickTabControl: NSSegmentedControl!
    private var modeBtn: NSButton!
    private var floatBtn: NSButton!

    private let compactWidth: CGFloat = 390
    private let splitWidth: CGFloat = 980
    private let panelHeight: CGFloat = 660
    private let toolbarHeight: CGFloat = 38

    private let cloudBaseURL = "https://fieldlog-web-production.up.railway.app"
    private let localBaseURL = "http://localhost:8787"

    private let kFloatEnabled = "FieldLogFloatEnabled"
    private let kSidekickOpen = "FieldLogSidekickOpen"
    private let kUseCloud = "FieldLogUseCloud"

    private var isFloating: Bool {
        get { UserDefaults.standard.object(forKey: kFloatEnabled) == nil ? true : UserDefaults.standard.bool(forKey: kFloatEnabled) }
        set { UserDefaults.standard.set(newValue, forKey: kFloatEnabled) }
    }

    private var isSidekickOpen: Bool {
        get { UserDefaults.standard.bool(forKey: kSidekickOpen) }
        set { UserDefaults.standard.set(newValue, forKey: kSidekickOpen) }
    }

    // Defaults to Cloud (Railway) so allowlisted users get the server-backed OpenAI key immediately
    private var useCloud: Bool {
        get { UserDefaults.standard.object(forKey: kUseCloud) == nil ? true : UserDefaults.standard.bool(forKey: kUseCloud) }
        set { UserDefaults.standard.set(newValue, forKey: kUseCloud) }
    }

    private var activeBaseURL: String {
        useCloud ? cloudBaseURL : localBaseURL
    }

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

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Toolbar / Menu Bar utility app (no Dock clutter)
        NSApp.setActivationPolicy(.accessory)
        setupMenuBarItem()
        setupWindow()
        applyFloatingState(isFloating)
        applySidekickState(isSidekickOpen, animate: false)
        loadCurrentServer()
        showPanelNearStatusItem()
    }

    // MARK: - Menu Bar Toolbar Item
    private func setupMenuBarItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            if #available(macOS 11.0, *),
               let img = NSImage(systemSymbolName: "waveform.circle.fill", accessibilityDescription: "FieldLog") {
                img.isTemplate = true
                button.image = img
            } else {
                button.title = "FL"
            }
            button.toolTip = "FieldLog — Click to toggle Camera/Voice, Right-click for menu"
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
    }

    @objc private func statusItemClicked(_ sender: NSStatusBarButton) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            let menu = NSMenu()
            menu.addItem(withTitle: window.isVisible ? "Hide FieldLog" : "Show FieldLog", action: #selector(toggleWindowVisibility), keyEquivalent: "")
            menu.addItem(withTitle: isSidekickOpen ? "Hide Sidekick" : "Open Sidekick", action: #selector(toggleSidekickAction), keyEquivalent: "\\")
            menu.addItem(NSMenuItem.separator())
            menu.addItem(withTitle: useCloud ? "Switch to Local Node (localhost:8787)" : "Switch to Cloud (Allowlist)", action: #selector(toggleServerMode), keyEquivalent: "")
            menu.addItem(withTitle: isFloating ? "Disable Always on Top" : "Float Above All Apps", action: #selector(toggleFloatAction), keyEquivalent: "")
            menu.addItem(NSMenuItem.separator())
            menu.addItem(withTitle: "Quit FieldLog", action: #selector(quitApp), keyEquivalent: "q")
            statusItem.menu = menu
            statusItem.button?.performClick(nil)
            statusItem.menu = nil
            return
        }
        toggleWindowVisibility()
    }

    @objc private func toggleWindowVisibility() {
        if window.isVisible {
            window.orderOut(nil)
        } else {
            showPanelNearStatusItem()
        }
    }

    private func showPanelNearStatusItem() {
        if let btn = statusItem.button, let btnWin = btn.window {
            let btnFrame = btnWin.frame
            let w = window.frame.width
            let h = window.frame.height
            let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            var x = btnFrame.midX - w / 2
            x = max(screenFrame.minX + 12, min(x, screenFrame.maxX - w - 12))
            let y = max(screenFrame.minY + 12, btnFrame.minY - h - 8)
            window.setFrameOrigin(NSPoint(x: x, y: y))
        } else {
            window.center()
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // MARK: - Window + Native Split Sidekick
    private func setupWindow() {
        let initialWidth = isSidekickOpen ? splitWidth : compactWidth
        let contentRect = NSRect(x: 0, y: 0, width: initialWidth, height: panelHeight)
        window = FloatingPanel(
            contentRect: contentRect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView, .utilityWindow],
            backing: .buffered,
            defer: false
        )
        window.title = "FieldLog"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.hidesOnDeactivate = false
        window.isFloatingPanel = true
        window.backgroundColor = NSColor(red: 0.035, green: 0.045, blue: 0.04, alpha: 1.0)
        window.minSize = NSSize(width: 340, height: 460)

        guard let root = window.contentView else { return }

        // Native dark top toolbar strip
        let toolbar = NSView(frame: NSRect(x: 0, y: root.bounds.height - toolbarHeight, width: root.bounds.width, height: toolbarHeight))
        toolbar.autoresizingMask = [.width, .minYMargin]
        toolbar.wantsLayer = true
        toolbar.layer?.backgroundColor = NSColor(red: 0.055, green: 0.068, blue: 0.06, alpha: 0.98).cgColor

        let borderLine = NSView(frame: NSRect(x: 0, y: 0, width: toolbar.bounds.width, height: 1))
        borderLine.autoresizingMask = [.width]
        borderLine.wantsLayer = true
        borderLine.layer?.backgroundColor = NSColor(white: 1.0, alpha: 0.1).cgColor
        toolbar.addSubview(borderLine)

        // Cloud / Local mode toggle button (placed to the right of traffic lights)
        modeBtn = NSButton(title: useCloud ? "Cloud" : "Local", target: self, action: #selector(toggleServerMode))
        modeBtn.bezelStyle = .rounded
        modeBtn.controlSize = .small
        modeBtn.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .medium)
        modeBtn.frame = NSRect(x: 78, y: 7, width: 64, height: 24)
        toolbar.addSubview(modeBtn)

        // Sidekick tab switcher (Dashboard | Transcriptions)
        sidekickTabControl = NSSegmentedControl(labels: ["Dashboard", "Transcripts"], trackingMode: .selectOne, target: self, action: #selector(sidekickTabChanged(_:)))
        sidekickTabControl.selectedSegment = 0
        sidekickTabControl.controlSize = .small
        sidekickTabControl.frame = NSRect(x: 150, y: 7, width: 170, height: 24)
        sidekickTabControl.isHidden = !isSidekickOpen
        toolbar.addSubview(sidekickTabControl)

        // Sidekick toggle button (right-aligned)
        sidekickToggleBtn = NSButton(title: isSidekickOpen ? "Hide Sidekick" : "Sidekick", target: self, action: #selector(toggleSidekickAction))
        sidekickToggleBtn.bezelStyle = .rounded
        sidekickToggleBtn.controlSize = .small
        sidekickToggleBtn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        sidekickToggleBtn.frame = NSRect(x: toolbar.bounds.width - 146, y: 7, width: 96, height: 24)
        sidekickToggleBtn.autoresizingMask = [.minXMargin]
        toolbar.addSubview(sidekickToggleBtn)

        // Float pin button
        floatBtn = NSButton(title: isFloating ? "Pin" : "Unpin", target: self, action: #selector(toggleFloatAction))
        floatBtn.bezelStyle = .rounded
        floatBtn.controlSize = .small
        floatBtn.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        floatBtn.frame = NSRect(x: toolbar.bounds.width - 46, y: 7, width: 38, height: 24)
        floatBtn.autoresizingMask = [.minXMargin]
        toolbar.addSubview(floatBtn)

        root.addSubview(toolbar)

        // Shared WKWebViewConfiguration so allowlist auth cookie works across BOTH panes
        let sharedStore = WKWebsiteDataStore.default()

        let camConfig = WKWebViewConfiguration()
        camConfig.websiteDataStore = sharedStore
        camConfig.mediaTypesRequiringUserActionForPlayback = []
        camConfig.userContentController.add(self, name: "floatToggle")
        camConfig.userContentController.add(self, name: "sidekickToggle")
        camConfig.userContentController.add(self, name: "windowDrag")

        let sideConfig = WKWebViewConfiguration()
        sideConfig.websiteDataStore = sharedStore
        sideConfig.mediaTypesRequiringUserActionForPlayback = []

        // Split view below toolbar
        let splitRect = NSRect(x: 0, y: 0, width: root.bounds.width, height: root.bounds.height - toolbarHeight)
        splitView = NSSplitView(frame: splitRect)
        splitView.autoresizingMask = [.width, .height]
        splitView.isVertical = true
        splitView.dividerStyle = .thin

        cameraWebView = WKWebView(frame: NSRect(x: 0, y: 0, width: compactWidth, height: splitRect.height), configuration: camConfig)
        cameraWebView.uiDelegate = self
        cameraWebView.navigationDelegate = self
        cameraWebView.setValue(false, forKey: "drawsBackground")

        sidekickContainer = NSView(frame: NSRect(x: 0, y: 0, width: splitWidth - compactWidth, height: splitRect.height))
        sidekickWebView = WKWebView(frame: sidekickContainer.bounds, configuration: sideConfig)
        sidekickWebView.autoresizingMask = [.width, .height]
        sidekickWebView.uiDelegate = self
        sidekickWebView.navigationDelegate = self
        sidekickWebView.setValue(false, forKey: "drawsBackground")
        sidekickContainer.addSubview(sidekickWebView)

        splitView.addArrangedSubview(cameraWebView)
        splitView.addArrangedSubview(sidekickContainer)
        root.addSubview(splitView)
    }

    // MARK: - Actions
    @objc private func toggleSidekickAction() {
        isSidekickOpen.toggle()
        applySidekickState(isSidekickOpen, animate: true)
    }

    private func applySidekickState(_ open: Bool, animate: Bool) {
        sidekickContainer.isHidden = !open
        sidekickTabControl.isHidden = !open
        sidekickToggleBtn.title = open ? "Hide Sidekick" : "Sidekick"

        var frame = window.frame
        let targetW = open ? max(splitWidth, frame.width) : compactWidth
        let delta = targetW - frame.width
        frame.size.width = targetW
        // Keep right edge anchored if near right side of screen
        if let screen = NSScreen.main?.visibleFrame, frame.maxX > screen.maxX - 12 {
            frame.origin.x = max(screen.minX + 12, frame.origin.x - delta)
        }
        window.setFrame(frame, display: true, animate: animate)
        if open {
            splitView.setPosition(compactWidth, ofDividerAt: 0)
            loadSidekickPane()
        }
    }

    @objc private func sidekickTabChanged(_ sender: NSSegmentedControl) {
        loadSidekickPane()
    }

    private func loadSidekickPane() {
        let path = sidekickTabControl.selectedSegment == 0 ? "/dashboard" : "/transcriptions"
        if let url = URL(string: activeBaseURL + path) {
            sidekickWebView.load(URLRequest(url: url))
        }
    }

    @objc private func toggleServerMode() {
        useCloud.toggle()
        modeBtn.title = useCloud ? "Cloud" : "Local"
        loadCurrentServer()
    }

    private func loadCurrentServer() {
        if !useCloud {
            ensureNodeRunning()
            waitForLocalServerAndLoad()
        } else {
            if let url = URL(string: cloudBaseURL + "/") {
                cameraWebView.load(URLRequest(url: url))
            }
            if isSidekickOpen {
                loadSidekickPane()
            }
        }
    }

    @objc private func toggleFloatAction() {
        isFloating.toggle()
        applyFloatingState(isFloating)
    }

    private func applyFloatingState(_ floating: Bool) {
        floatBtn?.title = floating ? "Pin" : "Unpin"
        if floating {
            window.isFloatingPanel = true
            window.level = .floating
            window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        } else {
            window.isFloatingPanel = false
            window.level = .normal
            window.collectionBehavior = []
        }
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }

    // MARK: - Local Node Management
    private func ensureNodeRunning() {
        if checkLocalServerAlive() { return }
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

    private func checkLocalServerAlive() -> Bool {
        guard let url = URL(string: "http://127.0.0.1:8787/api/node/info") else { return false }
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.4
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 { ok = true }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 0.5)
        return ok
    }

    private func waitForLocalServerAndLoad(attempt: Int = 0) {
        if checkLocalServerAlive() || attempt >= 25 {
            if let url = URL(string: localBaseURL + "/") {
                cameraWebView.load(URLRequest(url: url))
            }
            if isSidekickOpen {
                loadSidekickPane()
            }
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                self?.waitForLocalServerAndLoad(attempt: attempt + 1)
            }
        }
    }

    // MARK: - WKScriptMessageHandler
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "windowDrag" {
            if let event = NSApp.currentEvent { window.performDrag(with: event) }
        } else if message.name == "sidekickToggle" {
            toggleSidekickAction()
        } else if message.name == "floatToggle" {
            toggleFloatAction()
        }
    }

    // MARK: - WKUIDelegate (Camera & Mic permissions for Cloud + Localhost)
    @available(macOS 12.0, *)
    func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        if origin.host == "localhost" || origin.host == "127.0.0.1" || origin.host.hasSuffix(".up.railway.app") {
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
