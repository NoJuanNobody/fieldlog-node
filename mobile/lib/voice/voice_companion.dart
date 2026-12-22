import 'dart:async';
import 'dart:io';

import 'package:audioplayers/audioplayers.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';
import 'package:speech_to_text/speech_to_text.dart';

import '../settings/app_settings.dart';
import '../sync/fieldlog_client.dart';
import 'llm_client.dart';

enum VoiceMode { idle, listening, thinking, speaking, offline }

class VoiceTurnResult {
  VoiceTurnResult({
    required this.userText,
    required this.replyText,
    required this.mode,
    this.usedNode = false,
  });

  final String userText;
  final String replyText;
  final VoiceMode mode;
  final bool usedNode;
}

/// Push-to-talk / hands-free companion.
/// Prefers a paired fieldlog-node, then a standalone OpenAI-compatible key.
class VoiceCompanion {
  VoiceCompanion({
    AudioRecorder? recorder,
    SpeechToText? speech,
    FlutterTts? tts,
    AudioPlayer? player,
  })  : _recorderOverride = recorder,
        _speechOverride = speech,
        _ttsOverride = tts,
        _playerOverride = player;

  final AudioRecorder? _recorderOverride;
  final SpeechToText? _speechOverride;
  final FlutterTts? _ttsOverride;
  final AudioPlayer? _playerOverride;

  AudioRecorder? _recorder;
  SpeechToText? _speech;
  FlutterTts? _tts;
  AudioPlayer? _player;

  AudioRecorder get recorder =>
      _recorder ??= _recorderOverride ?? AudioRecorder();
  SpeechToText get speech => _speech ??= _speechOverride ?? SpeechToText();
  FlutterTts get tts => _tts ??= _ttsOverride ?? FlutterTts();
  AudioPlayer get player => _player ??= _playerOverride ?? AudioPlayer();
  final List<Map<String, String>> _history = [];
  Completer<String>? _listenCompleter;

  VoiceMode mode = VoiceMode.idle;
  String lastTranscript = '';
  String lastReply = '';

  Future<void> prepare() async {
    try {
      await tts.setSpeechRate(0.48);
      await tts.setVolume(1);
    } catch (_) {}
  }

  Future<bool> startNodeCapture() async {
    if (!await recorder.hasPermission()) return false;
    final dir = await getTemporaryDirectory();
    final path = p.join(dir.path, 'fieldlog_voice_turn.wav');
    await recorder.start(
      const RecordConfig(
        encoder: AudioEncoder.wav,
        sampleRate: 16000,
        numChannels: 1,
      ),
      path: path,
    );
    mode = VoiceMode.listening;
    return true;
  }

  Future<List<int>?> stopNodeCapture() async {
    final path = await recorder.stop();
    if (path == null) return null;
    final file = File(path);
    if (!await file.exists()) return null;
    return file.readAsBytes();
  }

  Future<VoiceTurnResult> runNodeTurn({
    required AppSettings settings,
    required List<int> wavBytes,
  }) async {
    mode = VoiceMode.thinking;
    final client = FieldLogClient(
      baseUrl: settings.normalizedNodeBaseUrl,
      token: settings.nodeToken,
    );
    try {
      final wav = await client.voiceTurn(wavBytes);
      if (wav == null || wav.isEmpty) {
        lastReply = 'I did not catch that.';
        await speak(lastReply);
        return VoiceTurnResult(
          userText: '',
          replyText: lastReply,
          mode: VoiceMode.speaking,
          usedNode: true,
        );
      }
      mode = VoiceMode.speaking;
      await player.play(BytesSource(wav));
      await player.onPlayerComplete.first.timeout(
        const Duration(seconds: 45),
        onTimeout: () {},
      );
      lastReply = 'Reply played from fieldlog-node.';
      return VoiceTurnResult(
        userText: lastTranscript,
        replyText: lastReply,
        mode: VoiceMode.idle,
        usedNode: true,
      );
    } finally {
      client.close();
      mode = VoiceMode.idle;
    }
  }

  Future<void> beginStandaloneListen({
    Duration timeout = const Duration(seconds: 30),
  }) async {
    final available = await speech.initialize();
    if (!available) {
      throw StateError('Speech recognition is unavailable on this device');
    }
    _listenCompleter = Completer<String>();
    mode = VoiceMode.listening;
    await speech.listen(
      listenOptions: SpeechListenOptions(
        listenFor: timeout,
        pauseFor: const Duration(seconds: 2),
      ),
      onResult: (result) {
        lastTranscript = result.recognizedWords;
        final completer = _listenCompleter;
        if (result.finalResult && completer != null && !completer.isCompleted) {
          completer.complete(result.recognizedWords);
        }
      },
    );
  }

  Future<String> waitForStandaloneListen({
    Duration timeout = const Duration(seconds: 10),
  }) async {
    final completer = _listenCompleter;
    if (completer == null) return lastTranscript.trim();
    final text = await completer.future.timeout(
      timeout,
      onTimeout: () => lastTranscript,
    );
    return text.trim();
  }

  Future<String> finishStandaloneListen({
    Duration timeout = const Duration(seconds: 2),
  }) async {
    final completer = _listenCompleter;
    var text = lastTranscript;
    if (completer != null && !completer.isCompleted) {
      text = await completer.future.timeout(
        timeout,
        onTimeout: () => lastTranscript,
      );
    } else if (completer != null) {
      text = await completer.future;
    }
    try {
      await speech.stop();
    } catch (_) {}
    _listenCompleter = null;
    return text.trim();
  }

  Future<String> listenOnce({Duration timeout = const Duration(seconds: 8)}) async {
    await beginStandaloneListen(timeout: timeout);
    final text = await waitForStandaloneListen(
      timeout: timeout + const Duration(seconds: 2),
    );
    return finishStandaloneListen().then((stopped) => stopped.isEmpty ? text : stopped);
  }

  Future<VoiceTurnResult> runStandaloneTurn({
    required AppSettings settings,
    String? transcript,
  }) async {
    final userText = (transcript ?? await listenOnce()).trim();
    lastTranscript = userText;
    if (userText.isEmpty) {
      lastReply = 'I did not catch that.';
      await speak(lastReply);
      return VoiceTurnResult(
        userText: '',
        replyText: lastReply,
        mode: VoiceMode.idle,
      );
    }
    if (_isNewSession(userText)) {
      await reset(settings);
      lastReply = 'New session started.';
      await speak(lastReply);
      return VoiceTurnResult(
        userText: userText,
        replyText: lastReply,
        mode: VoiceMode.idle,
      );
    }
    if (!settings.hasLlmKey) {
      mode = VoiceMode.offline;
      lastReply =
          'Voice companion is offline. Pair a fieldlog-node or add an API key in Settings. Your journal is still saved on this phone.';
      await speak(lastReply);
      return VoiceTurnResult(
        userText: userText,
        replyText: lastReply,
        mode: VoiceMode.offline,
      );
    }

    mode = VoiceMode.thinking;
    final llm = LlmClient(
      baseUrl: settings.llmBaseUrl,
      apiKey: settings.llmApiKey,
      model: settings.llmModel,
    );
    try {
      final reply = await llm.complete(userText: userText, history: _history);
      _history.add({'role': 'user', 'content': userText});
      _history.add({'role': 'assistant', 'content': reply});
      lastReply = reply.isEmpty ? 'I have nothing to add.' : reply;
      await speak(lastReply);
      return VoiceTurnResult(
        userText: userText,
        replyText: lastReply,
        mode: VoiceMode.idle,
      );
    } catch (_) {
      mode = VoiceMode.offline;
      lastReply =
          'I could not reach the language model. Recording and the vault still work offline.';
      await speak(lastReply);
      return VoiceTurnResult(
        userText: userText,
        replyText: lastReply,
        mode: VoiceMode.offline,
      );
    } finally {
      llm.close();
    }
  }

  Future<void> speak(String text) async {
    mode = VoiceMode.speaking;
    await tts.speak(text);
    await tts.awaitSpeakCompletion(true);
    mode = VoiceMode.idle;
  }

  Future<void> reset(AppSettings settings) async {
    _history.clear();
    lastTranscript = '';
    lastReply = '';
    if (settings.hasNode) {
      final client = FieldLogClient(
        baseUrl: settings.normalizedNodeBaseUrl,
        token: settings.nodeToken,
      );
      try {
        await client.voiceReset();
      } catch (_) {
        // Local reset still succeeds if the node is unreachable.
      } finally {
        client.close();
      }
    }
  }

  bool _isNewSession(String text) {
    final normalized = text.toLowerCase();
    return normalized.contains('start a new session') ||
        normalized.contains('new session');
  }

  Future<void> dispose() async {
    try {
      await _recorder?.dispose();
    } catch (_) {}
    try {
      await _player?.dispose();
    } catch (_) {}
    try {
      await _tts?.stop();
    } catch (_) {}
  }
}
