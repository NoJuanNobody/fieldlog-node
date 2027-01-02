import Cocoa
import WebKit
import AVFoundation
import CoreAudio
import CoreMedia
import CoreImage
import AudioToolbox
import ScreenCaptureKit
import Network
import UserNotifications

/// Native CoreAudio microphone capture via AVAudioEngine (bypasses WKWebView's
/// com.apple.WebKit.GPU VoiceProcessor zero-buffer bug on macOS when Bluetooth/VPIO is active).
final class NativeMicCapture {
    private let queue = DispatchQueue(label: "local.fieldlog.nativemic", qos: .userInteractive)
    private var engine: AVAudioEngine?
    private var active = false
    private var accum: [Float] = []
    private var agcGain: Float = 1.0
    private var tapBuffersReceived: UInt64 = 0
    private var configObserver: NSObjectProtocol?
    private var watchdogWork: DispatchWorkItem?
    var onMicPacket: ((String) -> Void)?

    private func logApp(_ msg: String) {
        let logFile = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/fieldlog-app.log").path
        let line = "[\(ISO8601DateFormatter().string(from: Date()))] NativeMicCapture: \(msg)\n"
        if let fh = FileHandle(forWritingAtPath: logFile) {
            fh.seekToEndOfFile()
            if let d = line.data(using: .utf8) { fh.write(d) }
            fh.closeFile()
        } else {
            try? line.write(toFile: logFile, atomically: true, encoding: .utf8)
        }
    }

    static func isBuiltInSpeakerOutput() -> Bool {
        var devID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let st = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &devID)
        guard st == noErr, devID != AudioDeviceID(kAudioObjectUnknown) else { return true }

        // Check device name first for headphones / AirPods / external headsets
        var nameRef: CFString? = nil
        var nameSize = UInt32(MemoryLayout<CFString?>.size)
        var nameAddr = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var devName = ""
        if AudioObjectGetPropertyData(devID, &nameAddr, 0, nil, &nameSize, &nameRef) == noErr, let cf = nameRef {
            devName = (cf as String).lowercased()
            let headphoneHints = ["headphone", "airpod", "earpod", "headset", "beats", "bose", "sony", "buds", "iem", "sennheiser", "jabra", "shure"]
            if headphoneHints.contains(where: { devName.contains($0) }) {
                return false
            }
        }

        // Check transport type (Bluetooth / USB / DisplayPort / HDMI -> not built-in speakers)
        var transport: UInt32 = 0
        var tSize = UInt32(MemoryLayout<UInt32>.size)
        var tAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyTransportType,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        if AudioObjectGetPropertyData(devID, &tAddr, 0, nil, &tSize, &transport) == noErr {
            if transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE {
                return false
            }
            if transport == kAudioDeviceTransportTypeBuiltIn {
                // Distinguish internal speakers ('ispk') vs 3.5mm headphones ('hdpn')
                var dataSrc: UInt32 = 0
                var dsSize = UInt32(MemoryLayout<UInt32>.size)
                var dsAddr = AudioObjectPropertyAddress(
                    mSelector: kAudioDevicePropertyDataSource,
                    mScope: kAudioDevicePropertyScopeOutput,
                    mElement: kAudioObjectPropertyElementMain
                )
                if AudioObjectGetPropertyData(devID, &dsAddr, 0, nil, &dsSize, &dataSrc) == noErr {
                    // 'hdpn' = 0x6864706E
                    if dataSrc == 0x6864706E { return false }
                    // 'ispk' = 0x6973706B
                    if dataSrc == 0x6973706B { return true }
                }
                return !devName.contains("headphone")
            }
        }
        // Default safe: treat external/unknown speakers as speaker-like unless clearly headphones
        return devName.contains("speaker") || devName.contains("macbook") || devName.contains("built-in") || devName.contains("imac") || devName.contains("studio display")
    }

    private func tearDownEngineLocked() {
        watchdogWork?.cancel()
        watchdogWork = nil
        if let obs = configObserver {
            NotificationCenter.default.removeObserver(obs)
            configObserver = nil
        }
        if let eng = self.engine {
            eng.inputNode.removeTap(onBus: 0)
            eng.stop()
        }
        self.engine = nil
    }

    private func startEngineLocked(reason: String) {
        tearDownEngineLocked()
        let eng = AVAudioEngine()
        let input = eng.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0 && fmt.channelCount > 0 else {
            self.logApp("invalid input format (\(reason)) sr=\(fmt.sampleRate) ch=\(fmt.channelCount)")
            return
        }
        let inRate = fmt.sampleRate
        let chCount = Int(fmt.channelCount)
        let ratio = inRate / 16000.0
        self.accum.removeAll(keepingCapacity: true)
        self.agcGain = 1.0
        self.tapBuffersReceived = 0
        input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { [weak self] buffer, _ in
            guard let self = self, let chData = buffer.floatChannelData else { return }
            let frameCount = Int(buffer.frameLength)
            guard frameCount > 0 else { return }
            self.tapBuffersReceived &+= 1
            let outLen = Int(Double(frameCount) / ratio)
            guard outLen > 0 else { return }
            // Scan all input channels and select the channel with highest peak energy
            // (prevents silence on multi-channel virtual/aggregate devices where ch0 is empty)
            var bestCh = 0
            var rawPeak: Float = 0.0
            let scanCh = max(1, min(chCount, Int(buffer.format.channelCount)))
            for c in 0..<scanCh {
                let ptr = chData[c]
                var chPeak: Float = 0.0
                for i in 0..<frameCount {
                    let a = abs(ptr[i])
                    if a > chPeak { chPeak = a }
                }
                if chPeak > rawPeak {
                    rawPeak = chPeak
                    bestCh = c
                }
            }
            let src = chData[bestCh]
            if rawPeak > 0.0002 {
                let desired = min(120.0, max(1.0, 0.28 / rawPeak))
                // Fast attack if clipping risk, smooth ramp-up for quiet mics
                let alpha: Float = desired < self.agcGain ? 0.5 : 0.25
                self.agcGain = self.agcGain + alpha * (desired - self.agcGain)
            }
            let g = self.agcGain
            self.accum.reserveCapacity(self.accum.count + outLen)
            for i in 0..<outLen {
                let idx = min(frameCount - 1, Int(Double(i) * ratio))
                let s = src[idx] * g
                self.accum.append(max(-0.98, min(0.98, s)))
            }
            while self.accum.count >= 1536 {
                let chunk = Array(self.accum.prefix(1536))
                self.accum.removeFirst(1536)
                let data = chunk.withUnsafeBufferPointer { ptr in
                    Data(buffer: ptr)
                }
                let b64 = data.base64EncodedString()
                DispatchQueue.main.async { [weak self] in
                    self?.onMicPacket?(b64)
                }
            }
        }
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: eng,
            queue: nil
        ) { [weak self] _ in
            self?.queue.async { [weak self] in
                guard let self = self, self.active else { return }
                self.logApp("audio configuration changed — restarting capture")
                self.startEngineLocked(reason: "route-change")
            }
        }
        do {
            eng.prepare()
            try eng.start()
            self.engine = eng
            self.active = true
            self.logApp("started (\(reason)) sr=\(inRate) ch=\(chCount)")
            // Watchdog: if AVAudioEngine delivers 0 buffers in 1.8s (e.g. stalled virtual/3ch device), restart once
            let wd = DispatchWorkItem { [weak self] in
                guard let self = self, self.active, self.tapBuffersReceived == 0 else { return }
                self.logApp("watchdog: 0 audio buffers after 1.8s (sr=\(inRate) ch=\(chCount)); restarting engine")
                self.startEngineLocked(reason: "watchdog-restart")
            }
            self.watchdogWork = wd
            self.queue.asyncAfter(deadline: .now() + 1.8, execute: wd)
        } catch {
            input.removeTap(onBus: 0)
            self.logApp("start failed (\(reason)): \(error.localizedDescription)")
        }
    }

    func start() {
        queue.async { [weak self] in
            guard let self = self else { return }
            if self.active { return }
            self.startEngineLocked(reason: "start")
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self = self, self.active else { return }
            self.active = false
            self.tearDownEngineLocked()
            self.accum.removeAll(keepingCapacity: false)
            self.logApp("stopped")
        }
    }
}

/// Zero-bridge local loopback MJPEG server (Discord-style low-latency frame pacing:
/// drops frames if socket is busy so latency never accumulates, avoids base64 + WKWebView JS bridge).
final class LocalScreenStreamServer {
    private let queue = DispatchQueue(label: "local.fieldlog.mjpeg", qos: .userInitiated)
    private var listener: NWListener?
    private var clients: [ObjectIdentifier: Client] = [:]
    private(set) var port: UInt16 = 0

    private final class Client {
        let conn: NWConnection
        var headerSent = false
        var sending = false
        init(conn: NWConnection) { self.conn = conn }
    }

    func start() {
        queue.async { [weak self] in
            guard let self = self, self.listener == nil else { return }
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            guard let nwListener = try? NWListener(using: params, on: .any) else { return }
            nwListener.stateUpdateHandler = { [weak self] state in
                if case .ready = state, let p = nwListener.port?.rawValue {
                    self?.port = p
                }
            }
            nwListener.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            self.listener = nwListener
            nwListener.start(queue: self.queue)
        }
    }

    private func handleConnection(_ conn: NWConnection) {
        let client = Client(conn: conn)
        let key = ObjectIdentifier(conn)
        conn.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                self?.clients.removeValue(forKey: key)
            default:
                break
            }
        }
        conn.start(queue: queue)
        // Consume HTTP request headers, then respond with multipart/x-mixed-replace stream
        conn.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] _, _, _, err in
            guard let self = self, err == nil else {
                conn.cancel()
                return
            }
            let header = "HTTP/1.1 200 OK\r\n" +
                "Content-Type: multipart/x-mixed-replace; boundary=fieldlogframe\r\n" +
                "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                "Pragma: no-cache\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n\r\n"
            client.sending = true
            conn.send(content: header.data(using: .utf8), completion: .contentProcessed { [weak self] sendErr in
                guard let self = self else { return }
                if sendErr != nil {
                    conn.cancel()
                    self.clients.removeValue(forKey: key)
                } else {
                    client.headerSent = true
                    client.sending = false
                    self.clients[key] = client
                }
            })
        }
    }

    func pushFrame(_ jpegData: Data) {
        queue.async { [weak self] in
            guard let self = self, !self.clients.isEmpty else { return }
            var packet = Data(capacity: jpegData.count + 96)
            let partHeader = "--fieldlogframe\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpegData.count)\r\n\r\n"
            packet.append(partHeader.data(using: .utf8)!)
            packet.append(jpegData)
            packet.append("\r\n".data(using: .utf8)!)

            for (key, client) in self.clients {
                // Discord-style backpressure: drop frame for slow client instead of queuing latency
                if !client.headerSent || client.sending { continue }
                client.sending = true
                client.conn.send(content: packet, completion: .contentProcessed { [weak self] err in
                    if err != nil {
                        client.conn.cancel()
                        self?.clients.removeValue(forKey: key)
                    } else {
                        client.sending = false
                    }
                })
            }
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self = self else { return }
            for (_, c) in self.clients { c.conn.cancel() }
            self.clients.removeAll()
            self.listener?.cancel()
            self.listener = nil
            self.port = 0
        }
    }
}

@available(macOS 13.0, *)
final class SystemAudioCapture: NSObject, SCStreamOutput, SCStreamDelegate {
    static let musicAppBundleIDs: Set<String> = [
        "com.spotify.client",
        "com.apple.Music",
        "com.tidal.desktop",
        "com.amazon.music",
        "com.soundcloud.desktop",
        "tv.plex.plexamp",
        "com.deezer.deezer-desktop",
        "com.qobuz.Qobuz"
    ]

    private var stream: SCStream?
    private var musicStream: SCStream?
    private let audioQueue = DispatchQueue(label: "local.fieldlog.sysaudio", qos: .userInteractive)
    private let musicQueue = DispatchQueue(label: "local.fieldlog.musicaudio", qos: .userInteractive)
    private let videoQueue = DispatchQueue(label: "local.fieldlog.screenvid", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    let screenServer = LocalScreenStreamServer()
    private var pcmAccumulator: [Int16] = []
    private var musicPcmAccumulator: [Int16] = []
    private let packetSamples = 1024 // 64ms @ 16kHz mono
    private var isRunning = false
    private var wantedRunning = false
    private var captureVideoEnabled = false
    private var lastSeparateMusicApps = true
    private var lastAllowSystemPrompt = false
    private var lastFramePushTime: CFAbsoluteTime = 0
    private var lastAudioCallbackAt: CFAbsoluteTime = 0
    private var lastNonSilentAt: CFAbsoluteTime = 0
    private var lastTelemetryLogAt: CFAbsoluteTime = 0
    private var lastSampleRate: Double = 0
    private var lastChannelCount: UInt32 = 0
    private var lastRms: Float = 0
    private var lastPeak: Float = 0
    private var watchdogRestarts: Int = 0
    private var watchdogTimer: DispatchSourceTimer?
    private var deviceChangeDebounce: DispatchWorkItem?
    private var defaultOutputDeviceID: AudioDeviceID = 0
    private var coreAudioListening = false
    private var restartInFlight = false
    var onAudioPacket: ((String) -> Void)?
    var onMusicAudioPacket: ((String) -> Void)?
    var onVideoFrame: ((String) -> Void)?
    var onStatusChange: ((Bool, String) -> Void)?
    var onTelemetry: (([String: Any]) -> Void)?

    private func logApp(_ msg: String) {
        let logURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/fieldlog-app.log")
        let line = "[\(ISO8601DateFormatter().string(from: Date()))] \(msg)\n"
        if let data = line.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: logURL.path),
               let fh = try? FileHandle(forWritingTo: logURL) {
                fh.seekToEndOfFile()
                fh.write(data)
                try? fh.close()
            } else {
                try? data.write(to: logURL)
            }
        }
    }

    func start(separateMusicApps: Bool, captureVideo: Bool = false, allowSystemPrompt: Bool = false) {
        stopInternal(notify: false)
        wantedRunning = true
        lastSeparateMusicApps = separateMusicApps
        lastAllowSystemPrompt = allowSystemPrompt
        captureVideoEnabled = captureVideo
        lastAudioCallbackAt = CFAbsoluteTimeGetCurrent()
        lastNonSilentAt = lastAudioCallbackAt
        installCoreAudioListeners()
        startWatchdog()
        let hasPerm = CGPreflightScreenCaptureAccess()
        logApp("SystemAudioCapture.start(separateMusic=\(separateMusicApps), captureVideo=\(captureVideo), cgPreflight=\(hasPerm), allowPrompt=\(allowSystemPrompt), output=\(describeDefaultOutputDevice()))")
        // Only invoke SCShareableContent when permission is already granted OR on the very first prompt attempt.
        // Calling SCShareableContent without permission forces macOS to pop the "Open System Settings / Deny" dialog every time.
        if !hasPerm && !allowSystemPrompt {
            logApp("Skipping SCShareableContent to avoid repeated macOS Screen Recording prompt (already prompted once)")
            DispatchQueue.main.async {
                self.onStatusChange?(false, "perm_needed")
            }
            return
        }
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: false) { [weak self] content, error in
            guard let self = self else { return }
            if let error = error {
                self.logApp("SCShareableContent error: \(error.localizedDescription)")
                DispatchQueue.main.async {
                    self.onStatusChange?(false, "perm_needed: \(error.localizedDescription)")
                }
                return
            }
            guard let content = content, let display = content.displays.first else {
                self.logApp("SCShareableContent: no display found")
                DispatchQueue.main.async {
                    self.onStatusChange?(false, "no_display")
                }
                return
            }

            let myBundleID = Bundle.main.bundleIdentifier ?? "local.fieldlog.node"
            let runningMusicApps = content.applications.filter {
                Self.musicAppBundleIDs.contains($0.bundleIdentifier)
            }
            let excludedApps = content.applications.filter { app in
                if app.bundleIdentifier == myBundleID { return true }
                if separateMusicApps && Self.musicAppBundleIDs.contains(app.bundleIdentifier) {
                    return true
                }
                return false
            }

            // Start dedicated Music Apps bus whenever music apps are separated & running
            if separateMusicApps && !runningMusicApps.isEmpty {
                let musicFilter = SCContentFilter(
                    display: display,
                    including: runningMusicApps,
                    exceptingWindows: []
                )
                let mCfg = SCStreamConfiguration()
                mCfg.capturesAudio = true
                mCfg.excludesCurrentProcessAudio = true
                mCfg.sampleRate = 48000
                mCfg.channelCount = 2
                mCfg.width = 2
                mCfg.height = 2
                mCfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)
                let mStream = SCStream(filter: musicFilter, configuration: mCfg, delegate: self)
                if (try? mStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: self.musicQueue)) != nil {
                    self.musicStream = mStream
                    mStream.startCapture { [weak self] mErr in
                        if let mErr = mErr {
                            self?.logApp("Music SCStream start failed: \(mErr.localizedDescription)")
                        } else {
                            let names = runningMusicApps.map { $0.applicationName }.joined(separator: ", ")
                            self?.logApp("Music SCStream active for: \(names)")
                        }
                    }
                }
            }

            let filter = SCContentFilter(
                display: display,
                excludingApplications: excludedApps,
                exceptingWindows: []
            )

            let cfg = SCStreamConfiguration()
            cfg.capturesAudio = true
            cfg.excludesCurrentProcessAudio = true
            cfg.sampleRate = 48000
            cfg.channelCount = 2
            if captureVideo {
                self.screenServer.start()
                cfg.width = 1920
                cfg.height = 1080
                cfg.minimumFrameInterval = CMTime(value: 1, timescale: 60)
                cfg.queueDepth = 4
                cfg.scalesToFit = true
                cfg.pixelFormat = kCVPixelFormatType_32BGRA
                cfg.showsCursor = true
            } else {
                // Minimal dummy video dimensions when audio-only
                cfg.width = 2
                cfg.height = 2
                cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)
            }

            let scStream = SCStream(filter: filter, configuration: cfg, delegate: self)
            do {
                try scStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: self.audioQueue)
                if captureVideo {
                    try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: self.videoQueue)
                }
                self.stream = scStream
                scStream.startCapture { [weak self] startErr in
                    guard let self = self else { return }
                    if let startErr = startErr {
                        self.logApp("SCStream startCapture failed: \(startErr.localizedDescription)")
                        DispatchQueue.main.async {
                            self.onStatusChange?(false, "start_failed: \(startErr.localizedDescription)")
                        }
                    } else {
                        self.isRunning = true
                        self.logApp("SCStream started cleanly (captureVideo=\(captureVideo))")
                        DispatchQueue.main.async {
                            let mode = captureVideo ? "screen+audio" : (separateMusicApps ? "active_music_separated" : "active")
                            self.onStatusChange?(true, mode)
                        }
                    }
                }
            } catch {
                self.logApp("SCStream addStreamOutput failed: \(error.localizedDescription)")
                DispatchQueue.main.async {
                    self.onStatusChange?(false, "output_failed: \(error.localizedDescription)")
                }
            }
        }
    }

    func stop() {
        wantedRunning = false
        stopInternal(notify: true)
        stopWatchdog()
    }

    private func stopInternal(notify: Bool) {
        isRunning = false
        captureVideoEnabled = false
        pcmAccumulator.removeAll(keepingCapacity: true)
        musicPcmAccumulator.removeAll(keepingCapacity: true)
        if let s = stream {
            stream = nil
            s.stopCapture { _ in }
        }
        if let ms = musicStream {
            musicStream = nil
            ms.stopCapture { _ in }
        }
        if notify {
            DispatchQueue.main.async { [weak self] in
                self?.onStatusChange?(false, "stopped")
            }
        }
    }

    private func recoverCapture(reason: String) {
        guard wantedRunning, !restartInFlight else { return }
        restartInFlight = true
        watchdogRestarts += 1
        logApp("SystemAudioCapture recover (\(reason)) restart #\(watchdogRestarts) sr=\(Int(lastSampleRate)) ch=\(lastChannelCount) rms=\(String(format: "%.4f", lastRms)) peak=\(String(format: "%.4f", lastPeak)) output=\(describeDefaultOutputDevice())")
        emitTelemetry(event: "recover", reason: reason)
        let sep = lastSeparateMusicApps
        let video = captureVideoEnabled
        let prompt = lastAllowSystemPrompt
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
            guard let self = self else { return }
            self.restartInFlight = false
            guard self.wantedRunning else { return }
            self.start(separateMusicApps: sep, captureVideo: video, allowSystemPrompt: prompt)
        }
    }

    private func startWatchdog() {
        stopWatchdog()
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        timer.schedule(deadline: .now() + 1.5, repeating: 1.5)
        timer.setEventHandler { [weak self] in
            self?.watchdogTick()
        }
        watchdogTimer = timer
        timer.resume()
    }

    private func stopWatchdog() {
        watchdogTimer?.cancel()
        watchdogTimer = nil
    }

    private func watchdogTick() {
        guard wantedRunning else { return }
        let now = CFAbsoluteTimeGetCurrent()
        emitTelemetry(event: "tick", reason: isRunning ? "running" : "starting")
        if isRunning && lastAudioCallbackAt > 0 && (now - lastAudioCallbackAt) > 2.8 {
            recoverCapture(reason: "stall_no_buffers")
            return
        }
        if isRunning && lastSampleRate > 0 && lastSampleRate <= 16000.0 && defaultOutputLooksLikeBluetoothHFP() {
            // Headset flipped into HFP; ScreenCaptureKit often keeps running but goes silent.
            if lastRms < 0.0008 && (now - lastNonSilentAt) > 4.0 {
                recoverCapture(reason: "bluetooth_hfp_silence")
            }
        }
    }

    private func emitTelemetry(event: String, reason: String) {
        let payload: [String: Any] = [
            "event": event,
            "reason": reason,
            "running": isRunning,
            "sampleRate": lastSampleRate,
            "channels": lastChannelCount,
            "rms": lastRms,
            "peak": lastPeak,
            "restarts": watchdogRestarts,
            "outputDevice": describeDefaultOutputDevice(),
            "outputSampleRate": currentOutputNominalSampleRate()
        ]
        DispatchQueue.main.async { [weak self] in
            self?.onTelemetry?(payload)
        }
    }

    private func installCoreAudioListeners() {
        guard !coreAudioListening else {
            refreshDefaultOutputDeviceListener()
            return
        }
        coreAudioListening = true
        var defaultOut = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let sys = AudioObjectID(kAudioObjectSystemObject)
        AudioObjectAddPropertyListenerBlock(sys, &defaultOut, DispatchQueue.main) { [weak self] _, _ in
            self?.handleOutputHardwareChange(reason: "default_output_changed")
        }
        var devicesAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        AudioObjectAddPropertyListenerBlock(sys, &devicesAddr, DispatchQueue.main) { [weak self] _, _ in
            self?.handleOutputHardwareChange(reason: "device_list_changed")
        }
        refreshDefaultOutputDeviceListener()
    }

    private func refreshDefaultOutputDeviceListener() {
        let newID = currentDefaultOutputDeviceID()
        if defaultOutputDeviceID != 0 && defaultOutputDeviceID != newID {
            var rateAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyNominalSampleRate,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            AudioObjectRemovePropertyListenerBlock(defaultOutputDeviceID, &rateAddr, DispatchQueue.main) { _, _ in }
        }
        defaultOutputDeviceID = newID
        guard newID != 0 else { return }
        var rateAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        AudioObjectAddPropertyListenerBlock(newID, &rateAddr, DispatchQueue.main) { [weak self] _, _ in
            self?.handleOutputHardwareChange(reason: "nominal_sample_rate_changed")
        }
    }

    private func handleOutputHardwareChange(reason: String) {
        refreshDefaultOutputDeviceListener()
        logApp("CoreAudio \(reason): \(describeDefaultOutputDevice()) @ \(Int(currentOutputNominalSampleRate())) Hz")
        emitTelemetry(event: "device_change", reason: reason)
        deviceChangeDebounce?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.recoverCapture(reason: reason)
        }
        deviceChangeDebounce = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45, execute: work)
    }

    private func currentDefaultOutputDeviceID() -> AudioDeviceID {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &deviceID)
        return status == noErr ? deviceID : 0
    }

    private func currentOutputNominalSampleRate() -> Double {
        let deviceID = currentDefaultOutputDeviceID()
        guard deviceID != 0 else { return 0 }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rate = Float64(0)
        var size = UInt32(MemoryLayout<Float64>.size)
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &rate)
        return status == noErr ? rate : 0
    }

    private func describeDefaultOutputDevice() -> String {
        let deviceID = currentDefaultOutputDeviceID()
        guard deviceID != 0 else { return "unknown" }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var name: CFString = "" as CFString
        var size = UInt32(MemoryLayout<CFString>.size)
        let status = withUnsafeMutablePointer(to: &name) { ptr -> OSStatus in
            AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, ptr)
        }
        if status == noErr {
            return name as String
        }
        return "device_\(deviceID)"
    }

    private func defaultOutputLooksLikeBluetoothHFP() -> Bool {
        let name = describeDefaultOutputDevice().lowercased()
        let rate = currentOutputNominalSampleRate()
        let bt = name.contains("airpods") || name.contains("bluetooth") || name.contains("jbl")
            || name.contains("headset") || name.contains("hands-free") || name.contains("beats")
        return bt && rate > 0 && rate <= 16000.0
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        isRunning = false
        logApp("SCStream didStopWithError: \(error.localizedDescription)")
        DispatchQueue.main.async { [weak self] in
            self?.onStatusChange?(false, "stopped_err: \(error.localizedDescription)")
        }
        if wantedRunning {
            recoverCapture(reason: "stream_stopped_err")
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard isRunning, CMSampleBufferDataIsReady(sampleBuffer) else { return }

        if type == .screen {
            guard captureVideoEnabled else { return }
            let now = CFAbsoluteTimeGetCurrent()
            // Discord-grade 60fps pacing over native loopback binary stream (zero JS bridge choke)
            let minInterval: CFTimeInterval = screenServer.port > 0 ? (1.0 / 60.0) : 0.05
            if now - lastFramePushTime < minInterval { return }
            guard let imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            lastFramePushTime = now
            let ciImage = CIImage(cvPixelBuffer: imgBuf)
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            if let jpegData = ciContext.jpegRepresentation(of: ciImage, colorSpace: colorSpace, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.78]) {
                if screenServer.port > 0 {
                    screenServer.pushFrame(jpegData)
                } else {
                    let b64 = jpegData.base64EncodedString()
                    DispatchQueue.main.async { [weak self] in
                        self?.onVideoFrame?(b64)
                    }
                }
            }
            return
        }

        guard type == .audio else { return }
        lastAudioCallbackAt = CFAbsoluteTimeGetCurrent()
        guard let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc) else { return }

        let asbd = asbdPtr.pointee
        let numFrames = CMSampleBufferGetNumSamples(sampleBuffer)
        if numFrames <= 0 { return }
        lastSampleRate = asbd.mSampleRate
        lastChannelCount = asbd.mChannelsPerFrame

        var blockBuffer: CMBlockBuffer?
        let bufferListSize = MemoryLayout<AudioBufferList>.size + MemoryLayout<AudioBuffer>.size * 4
        let rawPtr = UnsafeMutableRawPointer.allocate(byteCount: bufferListSize, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawPtr.deallocate() }
        let ablPtr = rawPtr.bindMemory(to: AudioBufferList.self, capacity: 1)

        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: bufferListSize,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let abl = UnsafeMutableAudioBufferListPointer(ablPtr)
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isSignedInt = (asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        guard !abl.isEmpty, (isFloat || isSignedInt) else { return }

        // Mix stereo/multi-channel PCM (Float32 or Int16 — Bluetooth/CoreAudio safe) to mono Float32
        var mono = [Float](repeating: 0, count: numFrames)
        if isFloat {
            if isNonInterleaved {
                let chCount = Float(abl.count)
                for buf in abl {
                    guard let mData = buf.mData else { continue }
                    let count = min(numFrames, Int(buf.mDataByteSize) / MemoryLayout<Float>.size)
                    let ptr = mData.assumingMemoryBound(to: Float.self)
                    for i in 0..<count { mono[i] += ptr[i] / chCount }
                }
            } else if let mData = abl[0].mData {
                let chCount = max(1, Int(asbd.mChannelsPerFrame))
                let totalFloats = Int(abl[0].mDataByteSize) / MemoryLayout<Float>.size
                let framesAvail = min(numFrames, totalFloats / chCount)
                let ptr = mData.assumingMemoryBound(to: Float.self)
                let invCh = 1.0 / Float(chCount)
                for i in 0..<framesAvail {
                    var sum: Float = 0
                    let base = i * chCount
                    for c in 0..<chCount { sum += ptr[base + c] }
                    mono[i] = sum * invCh
                }
            }
        } else if isSignedInt && asbd.mBitsPerChannel == 16 {
            if isNonInterleaved {
                let chCount = Float(abl.count)
                for buf in abl {
                    guard let mData = buf.mData else { continue }
                    let count = min(numFrames, Int(buf.mDataByteSize) / MemoryLayout<Int16>.size)
                    let ptr = mData.assumingMemoryBound(to: Int16.self)
                    for i in 0..<count { mono[i] += (Float(ptr[i]) / 32768.0) / chCount }
                }
            } else if let mData = abl[0].mData {
                let chCount = max(1, Int(asbd.mChannelsPerFrame))
                let totalSamples = Int(abl[0].mDataByteSize) / MemoryLayout<Int16>.size
                let framesAvail = min(numFrames, totalSamples / chCount)
                let ptr = mData.assumingMemoryBound(to: Int16.self)
                let invCh = 1.0 / (Float(chCount) * 32768.0)
                for i in 0..<framesAvail {
                    var sum: Float = 0
                    let base = i * chCount
                    for c in 0..<chCount { sum += Float(ptr[base + c]) }
                    mono[i] = sum * invCh
                }
            }
        }

        var sumSq: Float = 0
        var peak: Float = 0
        for s in mono {
            sumSq += s * s
            let a = abs(s)
            if a > peak { peak = a }
        }
        let rms = sqrt(sumSq / Float(max(1, mono.count)))
        lastRms = rms
        lastPeak = peak
        if rms >= 0.004 {
            lastNonSilentAt = CFAbsoluteTimeGetCurrent()
        }
        let nowTel = CFAbsoluteTimeGetCurrent()
        if nowTel - lastTelemetryLogAt >= 1.0 {
            lastTelemetryLogAt = nowTel
            logApp("sysaudio level sr=\(Int(asbd.mSampleRate)) ch=\(asbd.mChannelsPerFrame) frames=\(numFrames) rms=\(String(format: "%.4f", rms)) peak=\(String(format: "%.4f", peak))")
            emitTelemetry(event: "level", reason: rms < 0.0008 ? "silent" : "active")
        }

        // Downsample to 16kHz mono Int16 (boxcar anti-alias decimation for 44.1kHz/48kHz -> 16kHz)
        let isMusicBus = (stream === self.musicStream)
        let inRate = asbd.mSampleRate > 0 ? asbd.mSampleRate : 48000.0
        let step = max(1.0, inRate / 16000.0)
        var pos = 0.0
        let stepInt = max(1, Int(step.rounded()))
        while Int(pos) < mono.count {
            let start = Int(pos)
            let end = min(mono.count, start + stepInt)
            var acc: Float = 0
            for j in start..<end { acc += mono[j] }
            let avg = acc / Float(max(1, end - start))
            let clamped = max(-1.0, min(1.0, avg))
            let sample = Int16(clamped * 32767.0)
            if isMusicBus {
                musicPcmAccumulator.append(sample)
            } else {
                pcmAccumulator.append(sample)
            }
            pos += step
        }

        if isMusicBus {
            while musicPcmAccumulator.count >= packetSamples {
                let slice = Array(musicPcmAccumulator.prefix(packetSamples))
                musicPcmAccumulator.removeFirst(packetSamples)
                let data = slice.withUnsafeBufferPointer { Data(buffer: $0) }
                let b64 = data.base64EncodedString()
                DispatchQueue.main.async { [weak self] in
                    self?.onMusicAudioPacket?(b64)
                }
            }
        } else {
            while pcmAccumulator.count >= packetSamples {
                let slice = Array(pcmAccumulator.prefix(packetSamples))
                pcmAccumulator.removeFirst(packetSamples)
                let data = slice.withUnsafeBufferPointer { Data(buffer: $0) }
                let b64 = data.base64EncodedString()
                DispatchQueue.main.async { [weak self] in
                    self?.onAudioPacket?(b64)
                }
            }
        }
    }
}

/// Captures a virtual loopback input such as BlackHole 2ch so FieldLog can tap
/// coreaudiod through a Multi-Output Device instead of ScreenCaptureKit.
final class LoopbackAudioCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let audioQueue = DispatchQueue(label: "local.fieldlog.loopback", qos: .userInteractive)
    private var pcmAccumulator: [Int16] = []
    private let packetSamples = 1024
    private var isRunning = false
    var onAudioPacket: ((String) -> Void)?
    var onStatusChange: ((Bool, String) -> Void)?
    var onTelemetry: (([String: Any]) -> Void)?
    private var lastRms: Float = 0
    private var lastPeak: Float = 0
    private var lastSampleRate: Double = 0
    private var lastLogAt: CFAbsoluteTime = 0

    static func availableLoopbackDevices() -> [AVCaptureDevice] {
        let devices: [AVCaptureDevice]
        if #available(macOS 14.0, *) {
            devices = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.microphone, .external],
                mediaType: .audio,
                position: .unspecified
            ).devices
        } else {
            devices = AVCaptureDevice.devices(for: .audio)
        }
        return devices.filter { dev in
            let n = dev.localizedName.lowercased()
            return n.contains("blackhole") || n.contains("loopback") || n.contains("soundflower")
                || n.contains("vb-cable") || n.contains("virtual cable")
        }
    }

    static func preferredBlackHoleDevice() -> AVCaptureDevice? {
        let found = availableLoopbackDevices()
        return found.first(where: { $0.localizedName.lowercased().contains("blackhole 2ch") }) ?? found.first
    }

    func start(device: AVCaptureDevice) {
        stop()
        session.beginConfiguration()
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                onStatusChange?(false, "loopback_input_failed")
                return
            }
            session.addInput(input)
            let output = AVCaptureAudioDataOutput()
            output.setSampleBufferDelegate(self, queue: audioQueue)
            guard session.canAddOutput(output) else {
                session.commitConfiguration()
                onStatusChange?(false, "loopback_output_failed")
                return
            }
            session.addOutput(output)
            session.commitConfiguration()
            session.startRunning()
            isRunning = session.isRunning
            onStatusChange?(isRunning, isRunning ? "loopback:\(device.localizedName)" : "loopback_start_failed")
        } catch {
            session.commitConfiguration()
            onStatusChange?(false, "loopback_error: \(error.localizedDescription)")
        }
    }

    func stop() {
        isRunning = false
        pcmAccumulator.removeAll(keepingCapacity: true)
        if session.isRunning {
            session.stopRunning()
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard isRunning, CMSampleBufferDataIsReady(sampleBuffer) else { return }
        guard let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc) else { return }
        let asbd = asbdPtr.pointee
        lastSampleRate = asbd.mSampleRate
        let numFrames = CMSampleBufferGetNumSamples(sampleBuffer)
        if numFrames <= 0 { return }

        var blockBuffer: CMBlockBuffer?
        let bufferListSize = MemoryLayout<AudioBufferList>.size + MemoryLayout<AudioBuffer>.size * 4
        let rawPtr = UnsafeMutableRawPointer.allocate(byteCount: bufferListSize, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawPtr.deallocate() }
        let ablPtr = rawPtr.bindMemory(to: AudioBufferList.self, capacity: 1)
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: bufferListSize,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }
        let abl = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard !abl.isEmpty else { return }

        var mono = [Float](repeating: 0, count: numFrames)
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        if isFloat, let mData = abl[0].mData {
            let chCount = max(1, Int(asbd.mChannelsPerFrame))
            let nonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
            if nonInterleaved {
                let ch = Float(abl.count)
                for buf in abl {
                    guard let data = buf.mData else { continue }
                    let count = min(numFrames, Int(buf.mDataByteSize) / MemoryLayout<Float>.size)
                    let ptr = data.assumingMemoryBound(to: Float.self)
                    for i in 0..<count { mono[i] += ptr[i] / ch }
                }
            } else {
                let total = Int(abl[0].mDataByteSize) / MemoryLayout<Float>.size
                let frames = min(numFrames, total / chCount)
                let ptr = mData.assumingMemoryBound(to: Float.self)
                let inv = 1.0 / Float(chCount)
                for i in 0..<frames {
                    var sum: Float = 0
                    let base = i * chCount
                    for c in 0..<chCount { sum += ptr[base + c] }
                    mono[i] = sum * inv
                }
            }
        } else if asbd.mBitsPerChannel == 16, let mData = abl[0].mData {
            let chCount = max(1, Int(asbd.mChannelsPerFrame))
            let total = Int(abl[0].mDataByteSize) / MemoryLayout<Int16>.size
            let frames = min(numFrames, total / chCount)
            let ptr = mData.assumingMemoryBound(to: Int16.self)
            let inv = 1.0 / (Float(chCount) * 32768.0)
            for i in 0..<frames {
                var sum: Float = 0
                let base = i * chCount
                for c in 0..<chCount { sum += Float(ptr[base + c]) }
                mono[i] = sum * inv
            }
        }

        var sumSq: Float = 0
        var peak: Float = 0
        for s in mono {
            sumSq += s * s
            peak = max(peak, abs(s))
        }
        lastRms = sqrt(sumSq / Float(max(1, mono.count)))
        lastPeak = peak
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastLogAt >= 1.0 {
            lastLogAt = now
            onTelemetry?([
                "event": "loopback_level",
                "sampleRate": lastSampleRate,
                "channels": asbd.mChannelsPerFrame,
                "rms": lastRms,
                "peak": lastPeak,
                "source": "loopback"
            ])
        }

        let inRate = asbd.mSampleRate > 0 ? asbd.mSampleRate : 48000.0
        let step = max(1.0, inRate / 16000.0)
        var pos = 0.0
        let stepInt = max(1, Int(step.rounded()))
        while Int(pos) < mono.count {
            let start = Int(pos)
            let end = min(mono.count, start + stepInt)
            var acc: Float = 0
            for j in start..<end { acc += mono[j] }
            let avg = acc / Float(max(1, end - start))
            let clamped = max(-1.0, min(1.0, avg))
            pcmAccumulator.append(Int16(clamped * 32767.0))
            pos += step
        }
        while pcmAccumulator.count >= packetSamples {
            let slice = Array(pcmAccumulator.prefix(packetSamples))
            pcmAccumulator.removeFirst(packetSamples)
            let data = slice.withUnsafeBufferPointer { Data(buffer: $0) }
            let b64 = data.base64EncodedString()
            DispatchQueue.main.async { [weak self] in
                self?.onAudioPacket?(b64)
            }
        }
    }
}

final class LocalNodeSchemeHandler: NSObject, WKURLSchemeHandler {
    private let session = URLSession(configuration: .ephemeral)
    private var activeTasks: [ObjectIdentifier: URLSessionDataTask] = [:]
    private let lock = NSLock()
    private let localToken: String

    init(localToken: String) {
        self.localToken = localToken
        super.init()
    }

    func webView(_ webView: WKWebView, start urlSchemeTask: WKURLSchemeTask) {
        guard let reqUrl = urlSchemeTask.request.url else {
            urlSchemeTask.didFailWithError(URLError(.badURL))
            return
        }
        var comps = URLComponents(url: reqUrl, resolvingAgainstBaseURL: false)
        comps?.scheme = "http"
        comps?.host = "127.0.0.1"
        comps?.port = 8787
        guard let targetUrl = comps?.url else {
            urlSchemeTask.didFailWithError(URLError(.badURL))
            return
        }

        var localReq = URLRequest(url: targetUrl)
        localReq.httpMethod = urlSchemeTask.request.httpMethod ?? "GET"
        if let headers = urlSchemeTask.request.allHTTPHeaderFields {
            for (k, v) in headers {
                if k.lowercased() == "host" { continue }
                localReq.setValue(v, forHTTPHeaderField: k)
            }
        }
        localReq.setValue(localToken, forHTTPHeaderField: "X-FieldLog-Local-Token")
        localReq.httpBody = urlSchemeTask.request.httpBody

        let key = ObjectIdentifier(urlSchemeTask)
        let task = session.dataTask(with: localReq) { [weak self] data, response, error in
            guard let self = self else { return }
            self.lock.lock()
            let stillActive = self.activeTasks.removeValue(forKey: key) != nil
            self.lock.unlock()
            guard stillActive else { return }

            if let error = error {
                DispatchQueue.main.async { urlSchemeTask.didFailWithError(error) }
                return
            }
            let http = response as? HTTPURLResponse
            let status = http?.statusCode ?? 200
            var hdrs: [String: String] = [:]
            if let all = http?.allHeaderFields {
                for (k, v) in all {
                    hdrs[String(describing: k)] = String(describing: v)
                }
            }
            hdrs["Access-Control-Allow-Origin"] = "*"
            hdrs["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
            hdrs["Access-Control-Allow-Headers"] = "*"
            let outResp = HTTPURLResponse(
                url: reqUrl,
                statusCode: status,
                httpVersion: "HTTP/1.1",
                headerFields: hdrs
            ) ?? URLResponse(url: reqUrl, mimeType: http?.mimeType, expectedContentLength: data?.count ?? 0, textEncodingName: nil)

            DispatchQueue.main.async {
                urlSchemeTask.didReceive(outResp)
                if let d = data { urlSchemeTask.didReceive(d) }
                urlSchemeTask.didFinish()
            }
        }
        lock.lock()
        activeTasks[key] = task
        lock.unlock()
        task.resume()
    }

    func webView(_ webView: WKWebView, stop urlSchemeTask: WKURLSchemeTask) {
        let key = ObjectIdentifier(urlSchemeTask)
        lock.lock()
        let task = activeTasks.removeValue(forKey: key)
        lock.unlock()
        task?.cancel()
    }
}

final class FloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

final class NonDraggableContainerView: NSView {
    override var mouseDownCanMoveWindow: Bool { false }
}

final class ToolbarView: NSView {
    var contextMenuProvider: (() -> NSMenu)?
    override func menu(for event: NSEvent) -> NSMenu? {
        return contextMenuProvider?()
    }
    override func rightMouseDown(with event: NSEvent) {
        if let menu = contextMenuProvider?() {
            NSMenu.popUpContextMenu(menu, with: event, for: self)
        } else {
            super.rightMouseDown(with: event)
        }
    }
}

struct TrackedProcessInfo: Decodable {
    let id: String
    let pid: Int?
    let category: String?
    let label: String?
    let program: String?
    let args: [String]?
    let status: String?

    var displayLabel: String {
        if let l = label?.trimmingCharacters(in: .whitespacesAndNewlines), !l.isEmpty {
            return l
        }
        if let p = program?.trimmingCharacters(in: .whitespacesAndNewlines), !p.isEmpty {
            return (p as NSString).lastPathComponent
        }
        if let c = category, !c.isEmpty {
            return c
        }
        return id
    }

    var commandSummary: String {
        var parts: [String] = []
        if let p = program, !p.isEmpty { parts.append(p) }
        if let a = args, !a.isEmpty { parts.append(contentsOf: a) }
        let full = parts.joined(separator: " ")
        if full.count > 72 {
            return String(full.prefix(71)) + "…"
        }
        return full
    }
}

struct ProcessListResponse: Decodable {
    let active_count: Int
    let processes: [TrackedProcessInfo]
}

/// Lightweight, non-stealing bottom-right floating HUD for live subprocess activity.
final class ActivityHUDPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    private let titleLabel = NSTextField(labelWithString: "")
    private let listLabel = NSTextField(wrappingLabelWithString: "")
    private let stopAllBtn: NSButton
    private let containerView = NSView()
    private let dotView = NSView()
    var onStopAll: (() -> Void)?

    init() {
        stopAllBtn = NSButton(title: "Stop All", target: nil, action: nil)
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 310, height: 86),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        hidesOnDeactivate = false
        ignoresMouseEvents = false
        isMovableByWindowBackground = false

        containerView.wantsLayer = true
        containerView.layer?.backgroundColor = NSColor(red: 0.04, green: 0.065, blue: 0.055, alpha: 0.94).cgColor
        containerView.layer?.cornerRadius = 12
        containerView.layer?.borderWidth = 1
        containerView.layer?.borderColor = NSColor(red: 0.063, green: 0.725, blue: 0.506, alpha: 0.48).cgColor
        containerView.autoresizingMask = [.width, .height]
        contentView = containerView

        dotView.wantsLayer = true
        dotView.layer?.backgroundColor = NSColor(red: 0.204, green: 0.827, blue: 0.6, alpha: 1.0).cgColor
        dotView.layer?.cornerRadius = 4
        containerView.addSubview(dotView)

        titleLabel.font = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .semibold)
        titleLabel.textColor = NSColor(red: 0.204, green: 0.827, blue: 0.6, alpha: 1.0)
        titleLabel.lineBreakMode = .byTruncatingTail
        containerView.addSubview(titleLabel)

        stopAllBtn.target = self
        stopAllBtn.action = #selector(stopAllClicked)
        stopAllBtn.bezelStyle = .rounded
        stopAllBtn.controlSize = .small
        stopAllBtn.font = NSFont.systemFont(ofSize: 10.5, weight: .semibold)
        stopAllBtn.contentTintColor = NSColor(red: 0.988, green: 0.647, blue: 0.647, alpha: 1.0)
        containerView.addSubview(stopAllBtn)

        listLabel.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
        listLabel.textColor = NSColor(red: 0.85, green: 0.93, blue: 0.89, alpha: 0.95)
        listLabel.maximumNumberOfLines = 5
        listLabel.lineBreakMode = .byTruncatingTail
        containerView.addSubview(listLabel)
    }

    @objc private func stopAllClicked() {
        onStopAll?()
    }

    func update(activeCount: Int, running: [TrackedProcessInfo], shouldShow: Bool) {
        guard shouldShow && activeCount > 0 else {
            if isVisible { orderOut(nil) }
            return
        }

        titleLabel.stringValue = "\(activeCount) running"
        let maxLines = 4
        var lines: [String] = []
        for proc in running.prefix(maxLines) {
            let pidPart = proc.pid.map { " (pid \($0))" } ?? ""
            lines.append("• \(proc.displayLabel)\(pidPart)")
        }
        if running.count > maxLines {
            lines.append("  +\(running.count - maxLines) more…")
        }
        listLabel.stringValue = lines.joined(separator: "\n")

        let width: CGFloat = 310
        let lineCount = max(1, lines.count)
        let height: CGFloat = 44 + CGFloat(lineCount) * 16 + 10

        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let origin = NSPoint(x: screenFrame.maxX - width - 16, y: screenFrame.minY + 16)
        setFrame(NSRect(origin: origin, size: NSSize(width: width, height: height)), display: true)

        containerView.frame = NSRect(x: 0, y: 0, width: width, height: height)
        dotView.frame = NSRect(x: 12, y: height - 24, width: 8, height: 8)
        titleLabel.frame = NSRect(x: 26, y: height - 28, width: width - 110, height: 17)
        stopAllBtn.frame = NSRect(x: width - 80, y: height - 31, width: 70, height: 22)
        listLabel.frame = NSRect(x: 12, y: 10, width: width - 24, height: height - 46)

        if !isVisible {
            orderFrontRegardless()
        }
    }
}

final class FieldLogAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler, NSSplitViewDelegate {
    private var statusItem: NSStatusItem!
    private var statusHasImage = false
    private var window: FloatingPanel!
    private var detachedPipWindow: FloatingPanel?
    private var detachedPipWebView: WKWebView?
    private var splitView: NSSplitView!
    private var cameraWebView: WKWebView!
    private var sidekickContainer: NSView!
    private var sidekickWebView: WKWebView!

    private var sidekickToggleBtn: NSButton!
    private var sidekickTabControl: NSSegmentedControl!
    private var modeBtn: NSButton!
    private var audioBtn: NSButton!
    private var screenBtn: NSButton!
    private var systemAudioActive = false
    private var screenVideoActive = false
    private var systemAudioStatus = "idle"
    private var sysAudioCaptureObj: AnyObject?
    private let nativeMicCapture = NativeMicCapture()

    // Live Process Supervisor polling + floating HUD state
    private var activeProcessCount = 0
    private var runningProcesses: [TrackedProcessInfo] = []
    private var processPollTimer: DispatchSourceTimer?
    private let processPollQueue = DispatchQueue(label: "local.fieldlog.procpoll", qos: .utility)
    private lazy var processSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1.2
        cfg.timeoutIntervalForResource = 1.5
        return URLSession(configuration: cfg)
    }()
    private var activityHUD: ActivityHUDPanel?

    private let compactWidth: CGFloat = 580
    private let screenShareWidth: CGFloat = 940
    private let splitWidth: CGFloat = 1140
    private let panelHeight: CGFloat = 680
    private let toolbarHeight: CGFloat = 38
    private var preScreenShareFrame: NSRect?
    private var preScreenShareSidekickOpen = false

    private let cloudBaseURL = "https://fieldlog-web-production.up.railway.app"
    private let localBaseURL = "http://127.0.0.1:8787"
    private lazy var localAuthToken: String = {
        let tokenPath = URL(fileURLWithPath: self.dataDir).appendingPathComponent(".local_token")
        if let existing = try? String(contentsOf: tokenPath, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           existing.count >= 16 {
            return existing
        }
        let fresh = UUID().uuidString.replacingOccurrences(of: "-", with: "")
            + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        let dir = tokenPath.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? fresh.write(to: tokenPath, atomically: true, encoding: .utf8)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: tokenPath.path)
        return fresh
    }()
    private var pendingPairToken: String?
    private var cameraWebViewReady = false

    private let kVideoLayerMode = "FieldLogVideoLayerMode"
    private let kSidekickOpen = "FieldLogSidekickOpen"
    private let kUseCloud = "FieldLogUseCloud"
    private let kCaptureHeadphones = "FieldLogCaptureHeadphones"
    private let kSeparateMusic = "FieldLogSeparateMusic"
    private let kHasPromptedScreenPerm = "FieldLogHasPromptedScreenPerm"
    private let kSystemAudioSource = "FieldLogSystemAudioSource"
    private var loopbackCaptureObj: AnyObject?
    private var lastSysTelemetry: [String: Any] = [:]
    private let kShowActivityHUD = "FieldLogShowActivityHUD"

    private var showActivityHUD: Bool {
        get { UserDefaults.standard.object(forKey: kShowActivityHUD) == nil ? true : UserDefaults.standard.bool(forKey: kShowActivityHUD) }
        set { UserDefaults.standard.set(newValue, forKey: kShowActivityHUD) }
    }

    private var hasPromptedScreenPerm: Bool {
        get { UserDefaults.standard.bool(forKey: kHasPromptedScreenPerm) }
        set { UserDefaults.standard.set(newValue, forKey: kHasPromptedScreenPerm) }
    }

    // Opt-in only: never request macOS Screen/System-Audio capture on first launch
    private var captureHeadphones: Bool {
        get { UserDefaults.standard.object(forKey: kCaptureHeadphones) == nil ? false : UserDefaults.standard.bool(forKey: kCaptureHeadphones) }
        set { UserDefaults.standard.set(newValue, forKey: kCaptureHeadphones) }
    }

    private var separateMusicApps: Bool {
        get { UserDefaults.standard.object(forKey: kSeparateMusic) == nil ? true : UserDefaults.standard.bool(forKey: kSeparateMusic) }
        set { UserDefaults.standard.set(newValue, forKey: kSeparateMusic) }
    }

    /// "screencapture" (default) or "loopback" (BlackHole / virtual cable).
    private var systemAudioSource: String {
        get {
            let raw = UserDefaults.standard.string(forKey: kSystemAudioSource) ?? "screencapture"
            return raw == "loopback" ? "loopback" : "screencapture"
        }
        set { UserDefaults.standard.set(newValue, forKey: kSystemAudioSource) }
    }

    private var isFloating: Bool { false }

    /// Detachable video layer mode: "fullscreen", "pip", or "hidden"
    private var videoLayerMode: String {
        get {
            let raw = UserDefaults.standard.string(forKey: kVideoLayerMode) ?? "fullscreen"
            return (raw == "fullscreen" || raw == "pip" || raw == "hidden") ? raw : "fullscreen"
        }
        set {
            let clean = (newValue == "fullscreen" || newValue == "pip" || newValue == "hidden") ? newValue : "fullscreen"
            UserDefaults.standard.set(clean, forKey: kVideoLayerMode)
        }
    }

    private var isSidekickOpen: Bool {
        get { UserDefaults.standard.bool(forKey: kSidekickOpen) }
        set { UserDefaults.standard.set(newValue, forKey: kSidekickOpen) }
    }

    // Local-first default for new installs (preserves existing users' explicit preference)
    private var useCloud: Bool {
        get { UserDefaults.standard.object(forKey: kUseCloud) == nil ? false : UserDefaults.standard.bool(forKey: kUseCloud) }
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
        setupMainMenu()
        setupMenuBarItem()
        setupWindow()
        setupActivityHUD()
        applyVideoLayerMode(videoLayerMode, notifyWeb: false)
        applySidekickState(isSidekickOpen, animate: false)
        setupSystemAudioCapture()
        nativeMicCapture.onMicPacket = { [weak self] b64 in
            self?.cameraWebView?.evaluateJavaScript(
                "window.__fieldlogPushNativeMic && window.__fieldlogPushNativeMic('\(b64)')",
                completionHandler: nil
            )
        }
        loadCurrentServer()
        startProcessPolling()
        showPanelNearStatusItem()
    }

    func applicationWillTerminate(_ notification: Notification) {
        processPollTimer?.cancel()
        processPollTimer = nil
    }

    // MARK: - Live Process Visibility Polling & Floating Activity HUD
    private func resolveLocalToken() -> String? {
        if let envTok = ProcessInfo.processInfo.environment["FIELDLOG_LOCAL_TOKEN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !envTok.isEmpty {
            return envTok
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appendingPathComponent(".config/fieldlog/local_token").path,
            (dataDir as NSString).appendingPathComponent("local_token")
        ]
        for path in candidates {
            if let raw = try? String(contentsOfFile: path, encoding: .utf8) {
                let tok = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if !tok.isEmpty { return tok }
            }
        }
        return nil
    }

    private func setupActivityHUD() {
        let hud = ActivityHUDPanel()
        hud.onStopAll = { [weak self] in
            self?.killAllProcesses()
        }
        activityHUD = hud
    }

    private func startProcessPolling() {
        processPollTimer?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: processPollQueue)
        timer.schedule(deadline: .now() + 0.5, repeating: .milliseconds(1500), leeway: .milliseconds(150))
        timer.setEventHandler { [weak self] in
            self?.pollProcessesOnce()
        }
        processPollTimer = timer
        timer.resume()
    }

    private func pollProcessesOnce() {
        guard let url = URL(string: "http://127.0.0.1:8787/api/processes") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        if let token = resolveLocalToken() {
            req.setValue(token, forHTTPHeaderField: "X-FieldLog-Local-Token")
        }
        processSession.dataTask(with: req) { [weak self] data, resp, err in
            guard let self = self else { return }
            guard err == nil,
                  let http = resp as? HTTPURLResponse,
                  http.statusCode == 200,
                  let data = data,
                  let decoded = try? JSONDecoder().decode(ProcessListResponse.self, from: data) else {
                DispatchQueue.main.async {
                    if self.activeProcessCount != 0 || !self.runningProcesses.isEmpty {
                        self.activeProcessCount = 0
                        self.runningProcesses = []
                        self.updateStatusItemBadge()
                        self.activityHUD?.update(activeCount: 0, running: [], shouldShow: self.showActivityHUD)
                    }
                }
                return
            }
            let running = decoded.processes.filter { ($0.status ?? "running") == "running" }
            let count = max(decoded.active_count, running.count)
            DispatchQueue.main.async {
                self.activeProcessCount = count
                self.runningProcesses = running
                self.updateStatusItemBadge()
                self.activityHUD?.update(activeCount: count, running: running, shouldShow: self.showActivityHUD)
            }
        }.resume()
    }

    private func updateStatusItemBadge() {
        guard let button = statusItem?.button else { return }
        if activeProcessCount > 0 {
            button.title = statusHasImage ? " ● \(activeProcessCount)" : "FL ● \(activeProcessCount)"
            let names = runningProcesses.prefix(3).map { $0.displayLabel }.joined(separator: ", ")
            button.toolTip = "FieldLog — \(activeProcessCount) running: \(names)"
        } else {
            button.title = statusHasImage ? "" : "FL"
            button.toolTip = "FieldLog — Click to toggle Camera/Voice, Right-click for menu"
        }
    }

    private func killProcess(id: String) {
        let encoded = id.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? id
        guard let url = URL(string: "http://127.0.0.1:8787/api/processes/\(encoded)/kill") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        if let token = resolveLocalToken() {
            req.setValue(token, forHTTPHeaderField: "X-FieldLog-Local-Token")
        }
        processSession.dataTask(with: req) { [weak self] _, _, _ in
            self?.processPollQueue.asyncAfter(deadline: .now() + 0.15) {
                self?.pollProcessesOnce()
            }
        }.resume()
    }

    private func killAllProcesses() {
        guard let url = URL(string: "http://127.0.0.1:8787/api/processes/kill-all") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        if let token = resolveLocalToken() {
            req.setValue(token, forHTTPHeaderField: "X-FieldLog-Local-Token")
        }
        processSession.dataTask(with: req) { [weak self] _, _, _ in
            self?.processPollQueue.asyncAfter(deadline: .now() + 0.15) {
                self?.pollProcessesOnce()
            }
        }.resume()
    }

    @objc private func killSingleProcessMenuItem(_ sender: NSMenuItem) {
        if let procId = sender.representedObject as? String, !procId.isEmpty {
            killProcess(id: procId)
        }
    }

    @objc private func killAllProcessesAction() {
        killAllProcesses()
    }

    @objc private func toggleActivityHUDAction() {
        showActivityHUD.toggle()
        activityHUD?.update(activeCount: activeProcessCount, running: runningProcesses, shouldShow: showActivityHUD)
    }

    private func setupSystemAudioCapture() {
        guard #available(macOS 13.0, *) else { return }
        let cap = SystemAudioCapture()
        cap.onAudioPacket = { [weak self] b64 in
            guard let self = self else { return }
            if self.systemAudioSource == "loopback" { return }
            self.cameraWebView?.evaluateJavaScript(
                "window.__fieldlogPushSystemAudio && window.__fieldlogPushSystemAudio('\(b64)')",
                completionHandler: nil
            )
        }
        cap.onMusicAudioPacket = { [weak self] b64 in
            guard let self = self else { return }
            self.cameraWebView?.evaluateJavaScript(
                "window.__fieldlogPushMusicAudio && window.__fieldlogPushMusicAudio('\(b64)')",
                completionHandler: nil
            )
        }
        cap.onVideoFrame = { [weak self] b64 in
            guard let self = self else { return }
            self.cameraWebView?.evaluateJavaScript(
                "window.__fieldlogPushScreenFrame && window.__fieldlogPushScreenFrame('\(b64)')",
                completionHandler: nil
            )
        }
        cap.onStatusChange = { [weak self] active, status in
            guard let self = self else { return }
            if self.systemAudioSource == "loopback" { return }
            self.systemAudioActive = active
            self.systemAudioStatus = status
            if active {
                self.hasPromptedScreenPerm = true
            }
            if !active && (status.hasPrefix("perm_needed") || status.hasPrefix("start_failed")) {
                self.screenVideoActive = false
            }
            self.updateAudioButtonTitle()
            self.pushAudioStateToWebView()
        }
        cap.onTelemetry = { [weak self] payload in
            self?.lastSysTelemetry = payload
            self?.pushAudioStateToWebView()
        }
        self.sysAudioCaptureObj = cap

        let loop = LoopbackAudioCapture()
        loop.onAudioPacket = { [weak self] b64 in
            guard let self = self else { return }
            self.cameraWebView?.evaluateJavaScript(
                "window.__fieldlogPushSystemAudio && window.__fieldlogPushSystemAudio('\(b64)')",
                completionHandler: nil
            )
        }
        loop.onStatusChange = { [weak self] active, status in
            guard let self = self else { return }
            guard self.systemAudioSource == "loopback" else { return }
            self.systemAudioActive = active
            self.systemAudioStatus = status
            self.updateAudioButtonTitle()
            self.pushAudioStateToWebView()
        }
        loop.onTelemetry = { [weak self] payload in
            self?.lastSysTelemetry = payload
            self?.pushAudioStateToWebView()
        }
        self.loopbackCaptureObj = loop

        // Only auto-start system audio if user previously opted in AND already granted permission
        if captureHeadphones {
            startPreferredSystemAudioCapture(allowSystemPrompt: false)
        }
    }

    private func startPreferredSystemAudioCapture(allowSystemPrompt: Bool) {
        if systemAudioSource == "loopback" {
            if #available(macOS 13.0, *), let cap = sysAudioCaptureObj as? SystemAudioCapture {
                // Keep ScreenCaptureKit only when screen video is required; audio comes from loopback.
                if screenVideoActive {
                    cap.start(separateMusicApps: separateMusicApps, captureVideo: true, allowSystemPrompt: allowSystemPrompt)
                } else {
                    cap.stop()
                }
            }
            guard let device = LoopbackAudioCapture.preferredBlackHoleDevice() else {
                systemAudioActive = false
                systemAudioStatus = "loopback_missing"
                updateAudioButtonTitle()
                pushAudioStateToWebView()
                return
            }
            (loopbackCaptureObj as? LoopbackAudioCapture)?.start(device: device)
            return
        }
        (loopbackCaptureObj as? LoopbackAudioCapture)?.stop()
        if #available(macOS 13.0, *), let cap = sysAudioCaptureObj as? SystemAudioCapture {
            if captureHeadphones && (CGPreflightScreenCaptureAccess() || allowSystemPrompt) {
                cap.start(separateMusicApps: separateMusicApps, captureVideo: screenVideoActive, allowSystemPrompt: allowSystemPrompt)
            } else if screenVideoActive {
                cap.start(separateMusicApps: separateMusicApps, captureVideo: true, allowSystemPrompt: allowSystemPrompt)
            }
        }
    }

    private func stopPreferredSystemAudioCapture() {
        (loopbackCaptureObj as? LoopbackAudioCapture)?.stop()
        if #available(macOS 13.0, *), let cap = sysAudioCaptureObj as? SystemAudioCapture {
            cap.stop()
        }
    }

    // MARK: - fieldlog:// Deep Link Handler
    func application(_ application: NSApplication, open urls: [URL]) {
        for url in urls {
            guard url.scheme?.lowercased() == "fieldlog" else { continue }
            let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
            let token = comps?.queryItems?.first(where: { $0.name == "token" || $0.name == "code" })?.value
                ?? url.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            let clean = token.trimmingCharacters(in: .whitespacesAndNewlines)
            if !clean.isEmpty {
                handleIncomingPairToken(clean)
            }
        }
    }

    private func handleIncomingPairToken(_ token: String) {
        pendingPairToken = token
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.showPanelNearStatusItem()
            NSApp.activate(ignoringOtherApps: true)
            if self.cameraWebViewReady {
                self.dispatchPendingPairToken()
            }
        }
    }

    private func dispatchPendingPairToken() {
        guard let token = pendingPairToken, !token.isEmpty else { return }
        pendingPairToken = nil
        // Forward to local node SSE so all open panes receive it
        if let url = URL(string: "\(localBaseURL)/api/local/deep-link") {
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue(localAuthToken, forHTTPHeaderField: "X-FieldLog-Local-Token")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["token": token])
            URLSession.shared.dataTask(with: req).resume()
        }
        // Also invoke direct JS hook on both webviews
        if let jsonData = try? JSONSerialization.data(withJSONObject: [token]),
           let arrStr = String(data: jsonData, encoding: .utf8) {
            let js = "(() => { const [t] = \(arrStr); if (window.__fieldlogDeepLinkPair) window.__fieldlogDeepLinkPair(t); })()"
            cameraWebView?.evaluateJavaScript(js, completionHandler: nil)
            sidekickWebView?.evaluateJavaScript(js, completionHandler: nil)
        }
    }

    private func updateAudioButtonTitle() {
        let showFirstTimePerm = systemAudioStatus.hasPrefix("perm_needed") && !hasPromptedScreenPerm
        if let btn = audioBtn {
            if !captureHeadphones {
                btn.title = "Mics"
            } else if systemAudioActive {
                btn.title = separateMusicApps ? "Mix+🎧" : "Mix+All"
            } else if showFirstTimePerm {
                btn.title = "🎧 Perm"
            } else {
                btn.title = "Mix…"
            }
        }
        if let sbtn = screenBtn {
            if showFirstTimePerm {
                sbtn.title = "🖥 Perm"
            } else {
                sbtn.title = screenVideoActive ? "🖥 Live" : "🖥 Off"
            }
        }
    }

    private func pushAudioStateToWebView() {
        var streamUrlJs = "null"
        if #available(macOS 13.0, *), let cap = sysAudioCaptureObj as? SystemAudioCapture, screenVideoActive, cap.screenServer.port > 0 {
            streamUrlJs = "\"http://127.0.0.1:\(cap.screenServer.port)/screen.mjpg\""
        }
        let loopbacks = LoopbackAudioCapture.availableLoopbackDevices().map { $0.localizedName }
        let loopJson: String
        if let data = try? JSONSerialization.data(withJSONObject: loopbacks),
           let s = String(data: data, encoding: .utf8) {
            loopJson = s
        } else {
            loopJson = "[]"
        }
        let tel = lastSysTelemetry
        let sr = (tel["sampleRate"] as? Double) ?? 0
        let ch = (tel["channels"] as? UInt32) ?? (tel["channels"] as? Int).map { UInt32($0) } ?? 0
        let rms = (tel["rms"] as? Float) ?? Float((tel["rms"] as? Double) ?? 0)
        let peak = (tel["peak"] as? Float) ?? Float((tel["peak"] as? Double) ?? 0)
        let restarts = (tel["restarts"] as? Int) ?? 0
        let outName = (tel["outputDevice"] as? String) ?? ""
        let outRate = (tel["outputSampleRate"] as? Double) ?? 0
        let js = "window.__fieldlogSystemAudioState && window.__fieldlogSystemAudioState({native:true, enabled:\(captureHeadphones ? "true" : "false"), active:\(systemAudioActive ? "true" : "false"), screenActive:\(screenVideoActive ? "true" : "false"), screenStreamUrl:\(streamUrlJs), separateMusic:\(separateMusicApps ? "true" : "false"), permPrompted:\(hasPromptedScreenPerm ? "true" : "false"), status:\(systemAudioStatus.debugDescription), source:\"\(systemAudioSource)\", loopbackDevices:\(loopJson), sampleRate:\(sr), channels:\(ch), rms:\(rms), peak:\(peak), watchdogRestarts:\(restarts), outputDevice:\(outName.debugDescription), outputSampleRate:\(outRate)});"
        cameraWebView?.evaluateJavaScript(js, completionHandler: nil)
    }

    @objc private func toggleScreenCapture() {
        screenVideoActive.toggle()
        if screenVideoActive {
            captureHeadphones = true
        }
        applyScreenShareWindowLayout(active: screenVideoActive)
        if captureHeadphones || screenVideoActive {
            // Explicit user click on Screen Share always attempts ScreenCaptureKit
            // (with stable Apple Development signing, macOS remembers the grant across rebuilds)
            startPreferredSystemAudioCapture(allowSystemPrompt: screenVideoActive)
        } else {
            stopPreferredSystemAudioCapture()
        }
        updateAudioButtonTitle()
        pushAudioStateToWebView()
    }

    private func applyScreenShareWindowLayout(active: Bool) {
        if active {
            if preScreenShareFrame == nil {
                preScreenShareFrame = window.frame
                preScreenShareSidekickOpen = isSidekickOpen
            }
            // Give the shared screen the full widescreen canvas (hide sidekick if open)
            if isSidekickOpen {
                isSidekickOpen = false
                sidekickContainer.isHidden = true
                sidekickTabControl.isHidden = true
                sidekickToggleBtn.title = "Sidekick"
                pushSidekickStateToWebView()
            }

            let screenFrame = (window.screen ?? NSScreen.main)?.visibleFrame
                ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            let targetW = min(max(screenShareWidth, window.frame.width), screenFrame.width - 32)
            let targetH = min(max(620, window.frame.height), screenFrame.height - 40)

            // Expand horizontally from current center and keep fully inside visible screen
            var frame = window.frame
            let midX = frame.midX
            let maxY = frame.maxY
            frame.size = NSSize(width: targetW, height: targetH)
            frame.origin.x = max(screenFrame.minX + 16, min(midX - targetW / 2, screenFrame.maxX - targetW - 16))
            frame.origin.y = max(screenFrame.minY + 16, min(maxY - targetH, screenFrame.maxY - targetH - 16))

            window.setFrame(frame, display: true, animate: true)
            if let root = window.contentView {
                splitView.frame = NSRect(x: 0, y: 0, width: root.bounds.width, height: root.bounds.height - toolbarHeight)
            }
            splitView.adjustSubviews()
            splitView(splitView, resizeSubviewsWithOldSize: splitView.bounds.size)
        } else {
            let restoreSidekick = preScreenShareSidekickOpen
            let savedFrame = preScreenShareFrame
            preScreenShareFrame = nil
            preScreenShareSidekickOpen = false

            if restoreSidekick {
                isSidekickOpen = true
                applySidekickState(true, animate: true)
            } else if let prev = savedFrame {
                window.setFrame(prev, display: true, animate: true)
                if let root = window.contentView {
                    splitView.frame = NSRect(x: 0, y: 0, width: root.bounds.width, height: root.bounds.height - toolbarHeight)
                }
                splitView.adjustSubviews()
                splitView(splitView, resizeSubviewsWithOldSize: splitView.bounds.size)
            }
        }
    }

    @objc private func toggleHeadphoneCapture() {
        let allowPrompt = !hasPromptedScreenPerm
        if allowPrompt && !CGPreflightScreenCaptureAccess() {
            hasPromptedScreenPerm = true
        }
        captureHeadphones.toggle()
        if captureHeadphones || screenVideoActive {
            startPreferredSystemAudioCapture(allowSystemPrompt: allowPrompt)
        } else {
            stopPreferredSystemAudioCapture()
        }
        updateAudioButtonTitle()
        pushAudioStateToWebView()
    }

    @objc private func toggleSeparateMusicApps() {
        separateMusicApps.toggle()
        if captureHeadphones || screenVideoActive {
            startPreferredSystemAudioCapture(allowSystemPrompt: false)
        }
        updateAudioButtonTitle()
        pushAudioStateToWebView()
    }

    @objc private func toggleLoopbackSource() {
        systemAudioSource = systemAudioSource == "loopback" ? "screencapture" : "loopback"
        if captureHeadphones || screenVideoActive {
            startPreferredSystemAudioCapture(allowSystemPrompt: false)
        }
        updateAudioButtonTitle()
        pushAudioStateToWebView()
    }

    // MARK: - Main Menu (Apple Menu Bar: navigation, settings, capture & Edit shortcuts)
    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // FieldLog app menu
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        let settingsMenuItem = NSMenuItem(title: "Settings…", action: #selector(navigateToSettings), keyEquivalent: ",")
        settingsMenuItem.target = self
        appMenu.addItem(settingsMenuItem)
        let serverItem = NSMenuItem(title: "Toggle Local / Cloud Server", action: #selector(toggleServerMode), keyEquivalent: "")
        serverItem.target = self
        appMenu.addItem(serverItem)
        appMenu.addItem(NSMenuItem.separator())
        let quitItem = NSMenuItem(title: "Quit FieldLog", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        appMenu.addItem(quitItem)
        appItem.submenu = appMenu

        // Edit menu
        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu

        // View menu (replaces in-page dashboard/settings menu clutter)
        let viewItem = NSMenuItem()
        mainMenu.addItem(viewItem)
        let viewMenu = NSMenu(title: "View")
        let viewRoutes: [(String, String, String)] = [
            ("Harness", "/harness", "1"),
            ("Dashboard", "/dashboard", "2"),
            ("Transcriptions", "/transcriptions", "3"),
            ("Settings", "/settings", "4"),
            ("Camera / Voice", "/camera", "5"),
        ]
        for (title, path, key) in viewRoutes {
            let item = NSMenuItem(title: title, action: #selector(navigateMainViewMenuItem(_:)), keyEquivalent: key)
            item.target = self
            item.representedObject = path
            viewMenu.addItem(item)
        }
        viewMenu.addItem(NSMenuItem.separator())
        let extraRoutes: [(String, String)] = [
            ("Plugins", "/plugins"),
            ("EPK", "/epk"),
            ("Audio Routing Studio", "/audio"),
            ("Telemetry", "/telemetry"),
            ("Skydive", "/skydive"),
        ]
        for (title, path) in extraRoutes {
            let item = NSMenuItem(title: title, action: #selector(navigateMainViewMenuItem(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = path
            viewMenu.addItem(item)
        }
        viewMenu.addItem(NSMenuItem.separator())
        let videoLayerMenu = NSMenu(title: "Video Layer")
        for (label, modeKey) in [("Fullscreen", "fullscreen"), ("PiP Floating Window", "pip"), ("Hidden", "hidden")] {
            let mItem = NSMenuItem(title: label, action: #selector(selectVideoLayerModeMenuItem(_:)), keyEquivalent: "")
            mItem.target = self
            mItem.representedObject = modeKey
            videoLayerMenu.addItem(mItem)
        }
        let videoLayerSub = NSMenuItem(title: "Video Layer", action: nil, keyEquivalent: "")
        videoLayerSub.submenu = videoLayerMenu
        viewMenu.addItem(videoLayerSub)

        let sidekickItem = NSMenuItem(title: "Toggle Sidekick", action: #selector(toggleSidekickAction), keyEquivalent: "\\")
        sidekickItem.target = self
        viewMenu.addItem(sidekickItem)
        viewItem.submenu = viewMenu

        // Capture & Audio menu (settings moved out of the window chrome)
        let captureItem = NSMenuItem()
        mainMenu.addItem(captureItem)
        let captureMenu = NSMenu(title: "Audio & Capture")
        let captureActions: [(String, Selector, String)] = [
            ("Toggle Headphone Audio Capture", #selector(toggleHeadphoneCapture), ""),
            ("Toggle Separate Music Apps", #selector(toggleSeparateMusicApps), ""),
            ("Toggle BlackHole / Loopback Input", #selector(toggleLoopbackSource), ""),
            ("Toggle Screen Recording", #selector(toggleScreenCapture), ""),
            ("Toggle Floating Activity HUD", #selector(toggleActivityHUDAction), ""),
            ("Stop All Running Processes", #selector(killAllProcessesAction), ""),
        ]
        for (title, action, key) in captureActions {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.target = self
            captureMenu.addItem(item)
        }
        captureItem.submenu = captureMenu

        NSApp.mainMenu = mainMenu
    }

    @objc private func navigateToSettings() {
        navigateMainWindow(to: "/settings")
    }

    @objc private func navigateMainViewMenuItem(_ sender: NSMenuItem) {
        if let path = sender.representedObject as? String {
            navigateMainWindow(to: path)
        }
    }

    private func navigateMainWindow(to path: String) {
        let segMap: [String: Int] = ["/harness": 0, "/dashboard": 1, "/transcriptions": 2, "/settings": 3]
        if let idx = segMap[path] {
            sidekickTabControl?.selectedSegment = idx
        }
        if let url = URL(string: activeBaseURL + path) {
            if isSidekickOpen && path != "/camera" {
                sidekickWebView?.load(URLRequest(url: url))
                window.makeKeyAndOrderFront(nil)
                window.makeFirstResponder(sidekickWebView)
            } else {
                cameraWebView?.load(URLRequest(url: url))
                window.makeKeyAndOrderFront(nil)
                window.makeFirstResponder(cameraWebView)
            }
        }
    }

    // MARK: - Menu Bar Toolbar Item
    private func setupMenuBarItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            if let url = Bundle.main.url(forResource: "SignalBloom", withExtension: "png"),
               let img = NSImage(contentsOf: url) {
                img.size = NSSize(width: 19, height: 19)
                img.isTemplate = false
                button.image = img
                button.imagePosition = .imageLeading
                statusHasImage = true
            } else {
                button.title = "FL"
                statusHasImage = false
            }
            button.toolTip = "FieldLog — Click to toggle Camera/Voice, Right-click for menu"
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
    }

    private func buildContextMenu() -> NSMenu {
        let menu = NSMenu()
        let topItems: [(String, Selector, String)] = [
            (window.isVisible ? "Hide FieldLog" : "Show FieldLog", #selector(toggleWindowVisibility), ""),
            (isSidekickOpen ? "Hide Sidekick" : "Open Sidekick", #selector(toggleSidekickAction), "\\")
        ]
        for (title, action, key) in topItems {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.target = self
            menu.addItem(item)
        }

        // Dynamic Live Activity section
        menu.addItem(NSMenuItem.separator())
        let headerTitle = activeProcessCount > 0
            ? "Live Activity (\(activeProcessCount) running)"
            : "Live Activity (0 running)"
        let activityHeader = NSMenuItem(title: headerTitle, action: nil, keyEquivalent: "")
        activityHeader.isEnabled = false
        menu.addItem(activityHeader)

        if runningProcesses.isEmpty {
            let idleItem = NSMenuItem(title: "  Idle — no active subprocesses", action: nil, keyEquivalent: "")
            idleItem.isEnabled = false
            menu.addItem(idleItem)
        } else {
            for proc in runningProcesses {
                let pidStr = proc.pid.map { "\($0)" } ?? "—"
                let procItem = NSMenuItem(title: "  ● \(proc.displayLabel) (pid \(pidStr))", action: nil, keyEquivalent: "")
                let sub = NSMenu()
                if !proc.commandSummary.isEmpty {
                    let cmdInfo = NSMenuItem(title: proc.commandSummary, action: nil, keyEquivalent: "")
                    cmdInfo.isEnabled = false
                    sub.addItem(cmdInfo)
                    sub.addItem(NSMenuItem.separator())
                }
                let killItem = NSMenuItem(title: "Kill \(proc.displayLabel)", action: #selector(killSingleProcessMenuItem(_:)), keyEquivalent: "")
                killItem.target = self
                killItem.representedObject = proc.id
                sub.addItem(killItem)
                procItem.submenu = sub
                menu.addItem(procItem)
            }
            let killAllItem = NSMenuItem(title: "Kill All Running Processes", action: #selector(killAllProcessesAction), keyEquivalent: "")
            killAllItem.target = self
            menu.addItem(killAllItem)
        }

        let hudToggleItem = NSMenuItem(
            title: showActivityHUD ? "✓ Show Floating Activity HUD" : "Show Floating Activity HUD",
            action: #selector(toggleActivityHUDAction),
            keyEquivalent: ""
        )
        hudToggleItem.target = self
        menu.addItem(hudToggleItem)

        menu.addItem(NSMenuItem.separator())
        let videoLayerItem = NSMenuItem(title: "Video Layer", action: nil, keyEquivalent: "")
        let videoLayerMenu = NSMenu(title: "Video Layer")
        let videoModes: [(String, String)] = [
            ("Fullscreen", "fullscreen"),
            ("PiP Floating Window", "pip"),
            ("Hidden", "hidden")
        ]
        for (label, modeKey) in videoModes {
            let mItem = NSMenuItem(title: label, action: #selector(selectVideoLayerModeMenuItem(_:)), keyEquivalent: "")
            mItem.target = self
            mItem.representedObject = modeKey
            mItem.state = (videoLayerMode == modeKey) ? .on : .off
            videoLayerMenu.addItem(mItem)
        }
        videoLayerItem.submenu = videoLayerMenu
        menu.addItem(videoLayerItem)

        let bottomItems: [(String, Selector, String)?] = [
            (useCloud ? "Switch to Local Node (localhost:8787)" : "Switch to Cloud (Allowlist)", #selector(toggleServerMode), ""),
            (captureHeadphones ? "✓ Capture Headphone Audio" : "Capture Headphone Audio", #selector(toggleHeadphoneCapture), ""),
            (separateMusicApps ? "✓ Separate Music Apps (Spotify/Music)" : "Separate Music Apps (Spotify/Music)", #selector(toggleSeparateMusicApps), ""),
            (systemAudioSource == "loopback" ? "✓ Use BlackHole / Loopback Input" : "Use BlackHole / Loopback Input", #selector(toggleLoopbackSource), ""),
            nil,
            ("Quit FieldLog", #selector(quitApp), "q")
        ]
        for entry in bottomItems {
            if let (title, action, key) = entry {
                let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
                item.target = self
                menu.addItem(item)
            } else {
                menu.addItem(NSMenuItem.separator())
            }
        }
        return menu
    }

    @objc private func statusItemClicked(_ sender: NSStatusBarButton) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            let menu = buildContextMenu()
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
        let w = window.frame.width
        let h = window.frame.height
        let screenFrame = (window.screen ?? NSScreen.main)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        // Always anchor FieldLog cleanly to the top-right corner on launch/restart
        let x = max(screenFrame.minX + 12, screenFrame.maxX - w - 12)
        let y = max(screenFrame.minY + 12, screenFrame.maxY - h - 12)
        window.setFrameOrigin(NSPoint(x: x, y: y))
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // MARK: - Window + Native Split Sidekick
    private func setupWindow() {
        let initialWidth = isSidekickOpen ? splitWidth : compactWidth
        let contentRect = NSRect(x: 0, y: 0, width: initialWidth, height: panelHeight)
        window = FloatingPanel(
            contentRect: contentRect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "FieldLog"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.hidesOnDeactivate = false
        window.isFloatingPanel = false
        window.level = .normal
        window.collectionBehavior = []
        window.backgroundColor = NSColor(red: 0.035, green: 0.045, blue: 0.04, alpha: 1.0)
        window.minSize = NSSize(width: 540, height: 480)

        guard let root = window.contentView else { return }

        // Native dark top toolbar strip (right-click anywhere on toolbar for menu including Quit FieldLog)
        let toolbar = ToolbarView(frame: NSRect(x: 0, y: root.bounds.height - toolbarHeight, width: root.bounds.width, height: toolbarHeight))
        toolbar.autoresizingMask = [.width, .minYMargin]
        toolbar.wantsLayer = true
        toolbar.layer?.backgroundColor = NSColor(red: 0.055, green: 0.068, blue: 0.06, alpha: 0.98).cgColor
        toolbar.contextMenuProvider = { [weak self] in self?.buildContextMenu() ?? NSMenu() }

        let borderLine = NSView(frame: NSRect(x: 0, y: 0, width: toolbar.bounds.width, height: 1))
        borderLine.autoresizingMask = [.width]
        borderLine.wantsLayer = true
        borderLine.layer?.backgroundColor = NSColor(white: 1.0, alpha: 0.1).cgColor
        let spectrum = CAGradientLayer()
        spectrum.colors = [NSColor.systemBlue, .systemPink, .systemOrange, .systemYellow].map { $0.cgColor }
        spectrum.startPoint = CGPoint(x: 0, y: 0.5)
        spectrum.endPoint = CGPoint(x: 1, y: 0.5)
        spectrum.frame = borderLine.bounds
        spectrum.autoresizingMask = [.layerWidthSizable]
        borderLine.layer?.addSublayer(spectrum)
        toolbar.addSubview(borderLine)

        // Keep state buttons instantiated for menu/state sync, but keep settings clutter OUT of the window toolbar
        // (they live in the Apple Menu Bar → Audio & Capture / FieldLog and the menu bar status menu).
        modeBtn = NSButton(title: useCloud ? "Cloud" : "Local", target: self, action: #selector(toggleServerMode))
        audioBtn = NSButton(title: captureHeadphones ? "Mix+🎧" : "Mics", target: self, action: #selector(toggleHeadphoneCapture))
        screenBtn = NSButton(title: "🖥 Off", target: self, action: #selector(toggleScreenCapture))

        // Clean primary view switcher in the native toolbar (always visible)
        sidekickTabControl = NSSegmentedControl(labels: ["Harness", "Dashboard", "Transcriptions", "Settings"], trackingMode: .selectOne, target: self, action: #selector(sidekickTabChanged(_:)))
        sidekickTabControl.selectedSegment = 0
        sidekickTabControl.controlSize = .small
        sidekickTabControl.frame = NSRect(x: 78, y: 7, width: 320, height: 24)
        sidekickTabControl.isHidden = false
        toolbar.addSubview(sidekickTabControl)

        // Sidekick toggle button (right-aligned)
        sidekickToggleBtn = NSButton(title: isSidekickOpen ? "Hide Sidekick" : "Sidekick", target: self, action: #selector(toggleSidekickAction))
        sidekickToggleBtn.bezelStyle = .rounded
        sidekickToggleBtn.controlSize = .small
        sidekickToggleBtn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        sidekickToggleBtn.frame = NSRect(x: toolbar.bounds.width - 108, y: 7, width: 96, height: 24)
        sidekickToggleBtn.autoresizingMask = [.minXMargin]
        toolbar.addSubview(sidekickToggleBtn)

        root.addSubview(toolbar)

        // Shared WKWebViewConfiguration so allowlist auth cookie works across BOTH panes
        let sharedStore = WKWebsiteDataStore.default()
        let tokenJson = (try? String(data: JSONSerialization.data(withJSONObject: [localAuthToken]), encoding: .utf8)) ?? "[\"\"]"
        let mediaAlreadyAuthorized = AVCaptureDevice.authorizationStatus(for: .video) == .authorized
            && AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let localBridgeScript = WKUserScript(
            source: """
            window.__fieldlogLocalBase = 'fieldlog-local://local';
            window.__fieldlogLocalToken = (\(tokenJson))[0];
            window.__fieldlogMediaAuthorized = \(mediaAlreadyAuthorized ? "true" : "false");
            (function() {
              const hideWebNav = () => {
                if (document.getElementById('fl-native-hide-nav')) return;
                const st = document.createElement('style');
                st.id = 'fl-native-hide-nav';
                st.textContent = '.view-switcher { display: none !important; }';
                (document.head || document.documentElement).appendChild(st);
              };
              if (document.head) hideWebNav();
              else document.addEventListener('DOMContentLoaded', hideWebNav, { once: true });
            })();
            (function() {
              const origFetch = window.fetch.bind(window);
              window.fetch = function(input, init) {
                try {
                  const url = typeof input === 'string' ? input : (input && input.url) || '';
                  const isLocal = url.startsWith('/api/') || url.startsWith('http://127.0.0.1:8787/') || url.startsWith('http://localhost:8787/') || url.startsWith('fieldlog-local://');
                  if (isLocal && window.__fieldlogLocalToken) {
                    init = Object.assign({}, init);
                    const hdrs = new Headers(init.headers || (typeof input !== 'string' && input && input.headers) || {});
                    if (!hdrs.has('X-FieldLog-Local-Token')) {
                      hdrs.set('X-FieldLog-Local-Token', window.__fieldlogLocalToken);
                    }
                    init.headers = hdrs;
                  }
                } catch (_) {}
                return origFetch(input, init);
              };
            })();
            """,
            injectionTime: .atDocumentStart,
            forMainFrameOnly: false
        )

        let camConfig = WKWebViewConfiguration()
        camConfig.websiteDataStore = sharedStore
        camConfig.mediaTypesRequiringUserActionForPlayback = []
        camConfig.preferences.isElementFullscreenEnabled = true
        camConfig.setURLSchemeHandler(LocalNodeSchemeHandler(localToken: localAuthToken), forURLScheme: "fieldlog-local")
        camConfig.userContentController.addUserScript(localBridgeScript)
        camConfig.userContentController.add(self, name: "sidekickToggle")
        camConfig.userContentController.add(self, name: "floatToggle")
        camConfig.userContentController.add(self, name: "videoModeChange")
        camConfig.userContentController.add(self, name: "windowDrag")
        camConfig.userContentController.add(self, name: "systemAudioToggle")
        camConfig.userContentController.add(self, name: "nativeMicToggle")
        camConfig.userContentController.add(self, name: "separateMusicToggle")
        camConfig.userContentController.add(self, name: "systemAudioSource")
        camConfig.userContentController.add(self, name: "screenCaptureToggle")
        camConfig.userContentController.add(self, name: "copyText")
        camConfig.userContentController.add(self, name: "openPrivacySettings")
        camConfig.userContentController.add(self, name: "notifyIncomingCall")

        let sideConfig = WKWebViewConfiguration()
        sideConfig.websiteDataStore = sharedStore
        sideConfig.mediaTypesRequiringUserActionForPlayback = []
        sideConfig.setURLSchemeHandler(LocalNodeSchemeHandler(localToken: localAuthToken), forURLScheme: "fieldlog-local")
        sideConfig.userContentController.addUserScript(localBridgeScript)
        sideConfig.userContentController.add(self, name: "copyText")
        sideConfig.userContentController.add(self, name: "startCall")
        sideConfig.userContentController.add(self, name: "openPrivacySettings")
        sideConfig.userContentController.add(self, name: "focusWebView")

        // Split view below toolbar
        let splitRect = NSRect(x: 0, y: 0, width: root.bounds.width, height: root.bounds.height - toolbarHeight)
        splitView = NSSplitView(frame: splitRect)
        splitView.autoresizingMask = [.width, .height]
        splitView.isVertical = true
        splitView.dividerStyle = .thin
        splitView.delegate = self

        cameraWebView = WKWebView(frame: NSRect(x: 0, y: 0, width: compactWidth, height: splitRect.height), configuration: camConfig)
        cameraWebView.autoresizingMask = [.width, .height]
        cameraWebView.uiDelegate = self
        cameraWebView.navigationDelegate = self
        cameraWebView.setValue(false, forKey: "drawsBackground")

        sidekickContainer = NonDraggableContainerView(frame: NSRect(x: 0, y: 0, width: splitWidth - compactWidth, height: splitRect.height))
        sidekickContainer.autoresizingMask = [.width, .height]
        sidekickWebView = WKWebView(frame: sidekickContainer.bounds, configuration: sideConfig)
        sidekickWebView.translatesAutoresizingMaskIntoConstraints = false
        sidekickWebView.uiDelegate = self
        sidekickWebView.navigationDelegate = self
        sidekickWebView.setValue(false, forKey: "drawsBackground")
        sidekickContainer.addSubview(sidekickWebView)
        NSLayoutConstraint.activate([
            sidekickWebView.leadingAnchor.constraint(equalTo: sidekickContainer.leadingAnchor),
            sidekickWebView.trailingAnchor.constraint(equalTo: sidekickContainer.trailingAnchor),
            sidekickWebView.topAnchor.constraint(equalTo: sidekickContainer.topAnchor),
            sidekickWebView.bottomAnchor.constraint(equalTo: sidekickContainer.bottomAnchor),
        ])

        splitView.addArrangedSubview(cameraWebView)
        splitView.addArrangedSubview(sidekickContainer)
        root.addSubview(splitView)
    }

    // MARK: - NSSplitViewDelegate
    func splitView(_ splitView: NSSplitView, resizeSubviewsWithOldSize oldSize: NSSize) {
        let totalW = splitView.bounds.width
        let totalH = splitView.bounds.height
        let div = splitView.dividerThickness
        if sidekickContainer.isHidden {
            cameraWebView.frame = NSRect(x: 0, y: 0, width: totalW, height: totalH)
            return
        }
        let camW = min(max(480, compactWidth), max(480, totalW - 380 - div))
        let sideW = max(0, totalW - camW - div)
        cameraWebView.frame = NSRect(x: 0, y: 0, width: camW, height: totalH)
        sidekickContainer.frame = NSRect(x: camW + div, y: 0, width: sideW, height: totalH)
    }

    func splitView(_ splitView: NSSplitView, constrainMinCoordinate proposedMinimumPosition: CGFloat, ofSubviewAt dividerIndex: Int) -> CGFloat {
        return 480
    }

    func splitView(_ splitView: NSSplitView, constrainMaxCoordinate proposedMaximumPosition: CGFloat, ofSubviewAt dividerIndex: Int) -> CGFloat {
        return max(340, splitView.bounds.width - 360)
    }

    // MARK: - Actions
    @objc private func toggleSidekickAction() {
        isSidekickOpen.toggle()
        applySidekickState(isSidekickOpen, animate: false)
    }

    private func pushSidekickStateToWebView() {
        let js = "window.__fieldlogSidekickState && window.__fieldlogSidekickState(\(isSidekickOpen ? "true" : "false"));"
        cameraWebView?.evaluateJavaScript(js, completionHandler: nil)
    }

    private func applySidekickState(_ open: Bool, animate: Bool) {
        sidekickContainer.isHidden = !open
        sidekickTabControl.isHidden = false
        sidekickToggleBtn.title = open ? "Hide Sidekick" : "Sidekick"
        pushSidekickStateToWebView()

        var frame = window.frame
        let collapsedW = screenVideoActive ? screenShareWidth : compactWidth
        let targetW = open ? max(splitWidth, frame.width) : collapsedW
        let delta = targetW - frame.width
        frame.size.width = targetW
        // Keep right edge anchored if near right side of screen
        if let screen = NSScreen.main?.visibleFrame, frame.maxX > screen.maxX - 12 {
            frame.origin.x = max(screen.minX + 12, frame.origin.x - delta)
        }
        window.setFrame(frame, display: true, animate: false)
        if let root = window.contentView {
            splitView.frame = NSRect(x: 0, y: 0, width: root.bounds.width, height: root.bounds.height - toolbarHeight)
        }
        splitView.adjustSubviews()
        if open {
            splitView.setPosition(compactWidth, ofDividerAt: 0)
            splitView(splitView, resizeSubviewsWithOldSize: splitView.bounds.size)
            loadSidekickPane()
        } else {
            splitView(splitView, resizeSubviewsWithOldSize: splitView.bounds.size)
        }
    }

    @objc private func sidekickTabChanged(_ sender: NSSegmentedControl) {
        let path: String
        switch sender.selectedSegment {
        case 1: path = "/dashboard"
        case 2: path = "/transcriptions"
        case 3: path = "/settings"
        default: path = "/harness"
        }
        navigateMainWindow(to: path)
    }

    private func loadSidekickPane() {
        let path: String
        switch sidekickTabControl.selectedSegment {
        case 1: path = "/dashboard"
        case 2: path = "/transcriptions"
        case 3: path = "/settings"
        default: path = "/harness"
        }
        if let url = URL(string: activeBaseURL + path) {
            sidekickWebView.load(URLRequest(url: url))
            window.makeKeyAndOrderFront(nil)
            window.makeFirstResponder(sidekickWebView)
        }
    }

    @objc private func toggleServerMode() {
        useCloud.toggle()
        modeBtn.title = useCloud ? "Cloud" : "Local"
        loadCurrentServer()
    }

    private func loadCurrentServer() {
        // Always keep local node running so Cloud mode can federate all local archived videos seamlessly
        ensureNodeRunning()
        if !useCloud {
            waitForLocalServerAndLoad()
        } else {
            if let url = URL(string: cloudBaseURL + "/harness") {
                cameraWebView.load(URLRequest(url: url))
            }
            if isSidekickOpen {
                loadSidekickPane()
            }
        }
    }

    private func pushFloatingStateToWebView() {
        let js = "window.__setFloatingState && window.__setFloatingState(\(isFloating ? "true" : "false"));"
        cameraWebView?.evaluateJavaScript(js, completionHandler: nil)
    }

    private func pushVideoModeToWebView() {
        let js = "window.__fieldlogSetVideoMode && window.__fieldlogSetVideoMode('\(videoLayerMode)', { fromNative: true });"
        cameraWebView?.evaluateJavaScript(js, completionHandler: nil)
    }

    @objc private func selectVideoLayerModeMenuItem(_ sender: NSMenuItem) {
        if let mode = sender.representedObject as? String {
            applyVideoLayerMode(mode, notifyWeb: true)
        }
    }

    /// Opens a standalone floating OS window strictly for the PiP video feed (completely detached from the main app/Harness).
    private func openDetachedPipWindow() {
        if let existing = detachedPipWindow {
            existing.makeKeyAndOrderFront(nil)
            return
        }
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let pipW: CGFloat = 360
        let pipH: CGFloat = 216
        let rect = NSRect(
            x: screenFrame.maxX - pipW - 24,
            y: screenFrame.minY + 24,
            width: pipW,
            height: pipH
        )
        let panel = FloatingPanel(
            contentRect: rect,
            styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        panel.title = "FieldLog PiP"
        panel.titlebarAppearsTransparent = true
        panel.titleVisibility = .hidden
        panel.isMovableByWindowBackground = true
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.minSize = NSSize(width: 240, height: 144)

        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = cameraWebView.configuration.websiteDataStore
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.preferences.isElementFullscreenEnabled = true
        cfg.setURLSchemeHandler(LocalNodeSchemeHandler(localToken: localAuthToken), forURLScheme: "fieldlog-local")
        cfg.userContentController.add(self, name: "videoModeChange")

        let wv = WKWebView(frame: panel.contentView?.bounds ?? rect, configuration: cfg)
        wv.autoresizingMask = [.width, .height]
        wv.uiDelegate = self
        panel.contentView?.addSubview(wv)

        let base = useCloud ? cloudBaseURL : localBaseURL
        if let url = URL(string: base + "/camera?detached=pip") {
            wv.load(URLRequest(url: url))
        }

        detachedPipWindow = panel
        detachedPipWebView = wv
        panel.orderFrontRegardless()
    }

    private func closeDetachedPipWindow() {
        detachedPipWebView?.stopLoading()
        detachedPipWebView?.configuration.userContentController.removeScriptMessageHandler(forName: "videoModeChange")
        detachedPipWebView = nil
        detachedPipWindow?.orderOut(nil)
        detachedPipWindow = nil
    }

    /// Detaches PiP into its own standalone floating window so the main app/Harness stays normal.
    private func applyVideoLayerMode(_ mode: String, notifyWeb: Bool) {
        let normalized = (mode == "fullscreen" || mode == "pip" || mode == "hidden") ? mode : "fullscreen"
        videoLayerMode = normalized
        if normalized == "pip" {
            applyFloatingState(isFloating)
            openDetachedPipWindow()
        } else {
            closeDetachedPipWindow()
            applyFloatingState(isFloating)
        }
        if notifyWeb {
            pushVideoModeToWebView()
        }
    }

    private func applyFloatingState(_ floating: Bool) {
        if floating {
            window.isFloatingPanel = true
            window.level = .floating
            window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        } else {
            window.isFloatingPanel = false
            window.level = .normal
            window.collectionBehavior = []
        }
        pushFloatingStateToWebView()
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
        FIELDLOG_DATA_DIR="${FIELDLOG_DATA_DIR:-\(dataDir)}" FIELDLOG_BIND="127.0.0.1:8787" FIELDLOG_LOCAL_TOKEN="\(localAuthToken)" \
        nohup "\(nodeBin)" >> "\(logFile)" 2>&1 </dev/null &
        """
        task.arguments = ["-c", cmd]
        try? task.run()
    }

    private func checkLocalServerAlive() -> Bool {
        guard let url = URL(string: "http://127.0.0.1:8787/api/profile") else { return false }
        let sem = DispatchSemaphore(value: 0)
        var statusCode = 0
        var req = URLRequest(url: url)
        req.timeoutInterval = 0.4
        req.setValue(localAuthToken, forHTTPHeaderField: "X-FieldLog-Local-Token")
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse { statusCode = http.statusCode }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 0.5)
        if statusCode == 401 {
            // Stale fieldlog-node running with a mismatched token — restart it cleanly
            let killTask = Process()
            killTask.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            killTask.arguments = ["-x", "fieldlog-node"]
            try? killTask.run()
            killTask.waitUntilExit()
            usleep(200_000)
            return false
        }
        return statusCode == 200
    }

    private func waitForLocalServerAndLoad(attempt: Int = 0) {
        if checkLocalServerAlive() || attempt >= 25 {
            if let url = URL(string: localBaseURL + "/harness") {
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
        } else if message.name == "videoModeChange" {
            if let dict = message.body as? [String: Any], let mode = dict["mode"] as? String {
                applyVideoLayerMode(mode, notifyWeb: false)
            } else if let mode = message.body as? String {
                applyVideoLayerMode(mode, notifyWeb: false)
            }
        } else if message.name == "systemAudioToggle" {
            toggleHeadphoneCapture()
        } else if message.name == "nativeMicToggle" {
            let enable = (message.body as? Bool) ?? false
            if enable {
                let isSpeaker = NativeMicCapture.isBuiltInSpeakerOutput()
                cameraWebView?.evaluateJavaScript(
                    "window.__fieldlogOutputIsSpeaker = \(isSpeaker ? "true" : "false"); window.__fieldlogOutputIsOpenSpeaker = \(isSpeaker ? "true" : "false");",
                    completionHandler: nil
                )
                nativeMicCapture.start()
            } else {
                nativeMicCapture.stop()
            }
        } else if message.name == "separateMusicToggle" {
            toggleSeparateMusicApps()
        } else if message.name == "systemAudioSource" {
            if let src = message.body as? String, src == "loopback" || src == "screencapture" {
                systemAudioSource = src
                if captureHeadphones || screenVideoActive {
                    startPreferredSystemAudioCapture(allowSystemPrompt: false)
                }
                updateAudioButtonTitle()
                pushAudioStateToWebView()
            } else {
                toggleLoopbackSource()
            }
        } else if message.name == "screenCaptureToggle" {
            toggleScreenCapture()
        } else if message.name == "focusWebView" {
            NSApp.activate(ignoringOtherApps: true)
            window.makeKeyAndOrderFront(nil)
            window.makeFirstResponder(sidekickWebView)
        } else if message.name == "copyText" {
            if let text = message.body as? String, !text.isEmpty {
                let pb = NSPasteboard.general
                pb.clearContents()
                pb.setString(text, forType: .string)
            }
        } else if message.name == "startCall" {
            if let dict = message.body as? [String: Any],
               let peerId = dict["peerId"] as? String, !peerId.isEmpty {
                let relay = (dict["relay"] as? String) ?? ""
                let audioOnly = (dict["audioOnly"] as? Bool) ?? false
                if let pData = try? JSONSerialization.data(withJSONObject: [peerId, relay, audioOnly]),
                   let pJson = String(data: pData, encoding: .utf8) {
                    let js = "(() => { const [p, r, a] = \(pJson); if (window.fieldlogStartCall) window.fieldlogStartCall(p, r || undefined, !!a); })()"
                    cameraWebView.evaluateJavaScript(js, completionHandler: nil)
                }
            }
        } else if message.name == "openPrivacySettings" {
            let kind = (message.body as? String)?.lowercased() ?? "camera"
            let anchor = kind == "microphone" ? "Privacy_Microphone" : "Privacy_Camera"
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
                NSWorkspace.shared.open(url)
            }
        } else if message.name == "notifyIncomingCall" {
            let dict = message.body as? [String: Any]
            let caller = (dict?["callerName"] as? String) ?? "Someone"
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                if !self.window.isVisible {
                    self.showPanelNearStatusItem()
                }
                let center = UNUserNotificationCenter.current()
                center.requestAuthorization(options: [.alert, .sound]) { granted, _ in
                    guard granted else { return }
                    let content = UNMutableNotificationContent()
                    content.title = "Incoming FieldLog Call"
                    content.body = "\(caller) is calling you on FieldLog."
                    content.sound = .default
                    let req = UNNotificationRequest(identifier: "fieldlog-call-\(UUID().uuidString)", content: content, trigger: nil)
                    center.add(req, withCompletionHandler: nil)
                }
            }
        }
    }

    // MARK: - WKNavigationDelegate (auto-sign-in + download interception so Sidekick never gets stuck on raw export text)
    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        if let http = navigationResponse.response as? HTTPURLResponse {
            let disp = (http.allHeaderFields["Content-Disposition"] as? String)
                ?? (http.allHeaderFields["content-disposition"] as? String)
                ?? ""
            let urlPath = http.url?.path ?? ""
            if disp.lowercased().contains("attachment") || urlPath.contains("/export") {
                if let url = http.url {
                    downloadAttachmentToDownloads(url: url, contentDisposition: disp)
                }
                decisionHandler(.cancel)
                return
            }
        }
        decisionHandler(.allow)
    }

    private func downloadAttachmentToDownloads(url: URL, contentDisposition: String) {
        var filename = url.lastPathComponent
        if let range = contentDisposition.range(of: "filename=") {
            filename = String(contentDisposition[range.upperBound...])
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"' ;"))
        }
        if filename.isEmpty || filename == "export" {
            filename = "fieldlog-export.md"
        }
        URLSession.shared.dataTask(with: url) { data, _, _ in
            guard let data = data else { return }
            let dlDir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
                ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Downloads")
            let dest = dlDir.appendingPathComponent(filename)
            try? data.write(to: dest)
            DispatchQueue.main.async {
                NSWorkspace.shared.activateFileViewerSelecting([dest])
            }
        }.resume()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if webView === cameraWebView {
            cameraWebViewReady = true
            pushAudioStateToWebView()
            pushSidekickStateToWebView()
            pushFloatingStateToWebView()
            pushVideoModeToWebView()
            dispatchPendingPairToken()
        } else if webView === sidekickWebView {
            if webView.url?.path == "/harness" {
                window.makeFirstResponder(sidekickWebView)
            }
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
