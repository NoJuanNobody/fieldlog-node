import 'package:material_ui/material_ui.dart';

import '../settings/app_settings.dart';
import '../state/app_controller.dart';
import '../theme/fieldlog_theme.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _nodeUrl;
  late final TextEditingController _token;
  late final TextEditingController _email;
  late final TextEditingController _llmKey;
  late final TextEditingController _llmBase;
  late final TextEditingController _llmModel;
  late final TextEditingController _chunkMs;
  late bool _autoSync;
  late bool _wifiOnly;
  late bool _standalone;
  String? _testResult;

  @override
  void initState() {
    super.initState();
    final settings = widget.controller.settings;
    _nodeUrl = TextEditingController(text: settings.nodeBaseUrl);
    _token = TextEditingController(text: settings.nodeToken);
    _email = TextEditingController(text: settings.ownerEmail);
    _llmKey = TextEditingController(text: settings.llmApiKey);
    _llmBase = TextEditingController(text: settings.llmBaseUrl);
    _llmModel = TextEditingController(text: settings.llmModel);
    _chunkMs = TextEditingController(text: '${settings.chunkDurationMs}');
    _autoSync = settings.autoSync;
    _wifiOnly = settings.wifiOnlySync;
    _standalone = settings.voiceStandalonePreferred;
  }

  @override
  void dispose() {
    _nodeUrl.dispose();
    _token.dispose();
    _email.dispose();
    _llmKey.dispose();
    _llmBase.dispose();
    _llmModel.dispose();
    _chunkMs.dispose();
    super.dispose();
  }

  AppSettings _collect() {
    return AppSettings(
      nodeBaseUrl: _nodeUrl.text.trim(),
      nodeToken: _token.text.trim(),
      autoSync: _autoSync,
      wifiOnlySync: _wifiOnly,
      chunkDurationMs: int.tryParse(_chunkMs.text.trim()) ?? 5000,
      ownerEmail: _email.text.trim(),
      llmApiKey: _llmKey.text.trim(),
      llmBaseUrl: _llmBase.text.trim(),
      llmModel: _llmModel.text.trim(),
      voiceStandalonePreferred: _standalone,
    );
  }

  Future<void> _save() async {
    await widget.controller.saveSettings(_collect());
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Settings saved')),
    );
  }

  Future<void> _test() async {
    await widget.controller.saveSettings(_collect());
    try {
      final info = await widget.controller.testNode();
      setState(() {
        _testResult =
            'Connected · ${info.nodeId.substring(0, 8)} · ${info.entriesCount} entries · v${info.version}';
      });
    } catch (error) {
      setState(() => _testResult = 'Connection failed: $error');
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          const Text('Device', style: TextStyle(color: FieldLogColors.muted)),
          const SizedBox(height: 6),
          SelectableText(
            widget.controller.nodeId,
            key: const Key('settings-node-id'),
            style: const TextStyle(color: FieldLogColors.text, fontSize: 12),
          ),
          const SizedBox(height: 18),
          const Text('fieldlog-node', style: TextStyle(color: FieldLogColors.muted)),
          TextField(
            key: const Key('settings-node-url'),
            controller: _nodeUrl,
            decoration: const InputDecoration(
              labelText: 'Base URL',
              hintText: 'http://192.168.1.20:8787',
            ),
          ),
          TextField(
            key: const Key('settings-node-token'),
            controller: _token,
            obscureText: true,
            decoration: const InputDecoration(
              labelText: 'Bearer / local token',
            ),
          ),
          SwitchListTile(
            key: const Key('settings-auto-sync'),
            title: const Text('Auto-sync'),
            value: _autoSync,
            onChanged: (value) => setState(() => _autoSync = value),
          ),
          SwitchListTile(
            key: const Key('settings-wifi-only'),
            title: const Text('Wi-Fi only sync'),
            value: _wifiOnly,
            onChanged: (value) => setState(() => _wifiOnly = value),
          ),
          Row(
            children: [
              FilledButton(
                key: const Key('settings-test-node'),
                onPressed: _test,
                child: const Text('Test connection'),
              ),
              const SizedBox(width: 12),
              OutlinedButton(
                key: const Key('settings-sync-now'),
                onPressed: () async {
                  await widget.controller.saveSettings(_collect());
                  await widget.controller.syncNow();
                },
                child: const Text('Sync now'),
              ),
            ],
          ),
          if (_testResult != null)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                _testResult!,
                key: const Key('settings-test-result'),
                style: const TextStyle(color: FieldLogColors.muted),
              ),
            ),
          const SizedBox(height: 18),
          const Text('Standalone voice', style: TextStyle(color: FieldLogColors.muted)),
          SwitchListTile(
            key: const Key('settings-standalone-voice'),
            title: const Text('Prefer on-device STT/TTS'),
            value: _standalone,
            onChanged: (value) => setState(() => _standalone = value),
          ),
          TextField(
            key: const Key('settings-llm-key'),
            controller: _llmKey,
            obscureText: true,
            decoration: const InputDecoration(labelText: 'OpenRouter / OpenAI API key'),
          ),
          TextField(
            key: const Key('settings-llm-base'),
            controller: _llmBase,
            decoration: const InputDecoration(labelText: 'API base URL'),
          ),
          TextField(
            key: const Key('settings-llm-model'),
            controller: _llmModel,
            decoration: const InputDecoration(labelText: 'Model'),
          ),
          const SizedBox(height: 18),
          TextField(
            key: const Key('settings-owner-email'),
            controller: _email,
            decoration: const InputDecoration(labelText: 'Owner email (optional)'),
          ),
          TextField(
            key: const Key('settings-chunk-ms'),
            controller: _chunkMs,
            keyboardType: TextInputType.number,
            decoration: const InputDecoration(labelText: 'Chunk duration (ms)'),
          ),
          const SizedBox(height: 18),
          FilledButton(
            key: const Key('settings-save'),
            onPressed: _save,
            child: const Text('Save'),
          ),
        ],
      ),
    );
  }
}
