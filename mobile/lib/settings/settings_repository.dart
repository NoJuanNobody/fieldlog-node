import 'dart:convert';

import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'app_settings.dart';

abstract class SettingsRepository {
  Future<AppSettings> load();
  Future<void> save(AppSettings settings);
}

class PersistentSettingsRepository implements SettingsRepository {
  PersistentSettingsRepository({
    FlutterSecureStorage? secureStorage,
  }) : _secure = secureStorage ?? const FlutterSecureStorage();

  static const _prefsKey = 'fieldlog_settings_v1';
  static const _tokenKey = 'fieldlog_node_token';
  static const _llmKey = 'fieldlog_llm_api_key';

  final FlutterSecureStorage _secure;

  @override
  Future<AppSettings> load() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_prefsKey);
    String token = '';
    String llmKey = '';
    try {
      token = await _secure.read(key: _tokenKey) ?? '';
      llmKey = await _secure.read(key: _llmKey) ?? '';
    } catch (_) {}
    if (raw == null || raw.isEmpty) {
      return AppSettings(nodeToken: token, llmApiKey: llmKey);
    }
    return AppSettings.fromPublicJson(
      jsonDecode(raw) as Map<String, dynamic>,
      nodeToken: token,
      llmApiKey: llmKey,
    );
  }

  @override
  Future<void> save(AppSettings settings) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_prefsKey, jsonEncode(settings.toPublicJson()));
    try {
      await _secure.write(key: _tokenKey, value: settings.nodeToken);
      await _secure.write(key: _llmKey, value: settings.llmApiKey);
    } catch (_) {
      await prefs.setString(_tokenKey, settings.nodeToken);
      await prefs.setString(_llmKey, settings.llmApiKey);
    }
  }
}

class MemorySettingsRepository implements SettingsRepository {
  MemorySettingsRepository([AppSettings? initial])
      : _settings = initial ?? AppSettings();

  AppSettings _settings;

  @override
  Future<AppSettings> load() async => _settings.copy();

  @override
  Future<void> save(AppSettings settings) async {
    _settings = settings.copy();
  }
}
