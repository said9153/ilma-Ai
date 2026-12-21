// Ilma AI — তিনটা থিম: Neo Dark (ডিফল্ট), Dark, Light
// website-এর style.css-এর একই রং।

import 'package:material_ui/material_ui.dart';

enum AppTheme { neo, dark, light }

AppTheme themeFromName(String? name) => AppTheme.values.firstWhere(
  (t) => t.name == name,
  orElse: () => AppTheme.neo,
);

/// থিমের নিজস্ব রং — `context.cz` দিয়ে পাওয়া যায়।
class CzColors extends ThemeExtension<CzColors> {
  const CzColors({
    required this.base,
    required this.glowA,
    required this.glowB,
    required this.panel,
    required this.panel2,
    required this.border,
    required this.borderStrong,
    required this.text,
    required this.muted,
    required this.faint,
    required this.accent,
    required this.accentText,
    required this.accentGrad,
    required this.heroGrad,
    required this.heroBorder,
    required this.heroText,
    required this.heroMuted,
    required this.zenGrad,
    required this.glass,
    required this.glassBorder,
    required this.track,
    required this.mcBase,
    required this.codeBg,
    required this.navBg,
    required this.glow,
    required this.isLight,
  });

  final Color base,
      glowA,
      glowB,
      panel,
      panel2,
      border,
      borderStrong,
      text,
      muted,
      faint;
  final Color accent,
      accentText,
      heroBorder,
      heroText,
      heroMuted,
      glass,
      glassBorder,
      track,
      mcBase,
      codeBg,
      navBg;
  final Gradient accentGrad, heroGrad, zenGrad;
  final List<BoxShadow> glow;
  final bool isLight;

  static const ok = Color(0xFF22C55E);
  static const warn = Color(0xFFF59E0B);
  static const err = Color(0xFFEF4444);
  static const gold = Color(0xFFFBBF24);

  static const neo = CzColors(
    base: Color(0xFF07051A),
    glowA: Color(0x3D7C4DFF),
    glowB: Color(0x1A22D3EE),
    panel: Color(0xA8140E34),
    panel2: Color(0x9E1E164A),
    border: Color(0x338B74FF),
    borderStrong: Color(0x7AA08CFF),
    text: Color(0xFFF4F1FF),
    muted: Color(0xFFAAA5D1),
    faint: Color(0xFF716C9C),
    accent: Color(0xFF8B5CF6),
    accentText: Color(0xFFB9A2FF),
    accentGrad: LinearGradient(
      colors: [Color(0xFF8B5CF6), Color(0xFF6D5DFC), Color(0xFF4F6BFF)],
    ),
    heroGrad: LinearGradient(
      begin: Alignment.topLeft,
      end: Alignment.bottomRight,
      colors: [
        Color(0xFF22106A),
        Color(0xFF3A1596),
        Color(0xFF2B1385),
        Color(0xFF170C4C),
      ],
    ),
    heroBorder: Color(0x66AA8CFF),
    heroText: Colors.white,
    heroMuted: Color(0xFFD8D0FF),
    zenGrad: LinearGradient(
      colors: [Color(0xFFA78BFA), Color(0xFFC084FC), Color(0xFFE879F9)],
    ),
    glass: Color(0x2E7864FF),
    glassBorder: Color(0x66BEAAFF),
    track: Color(0x298B74FF),
    mcBase: Color(0xFF130D3C),
    codeBg: Color(0xFF0A0822),
    navBg: Color(0xCC0C0828),
    glow: [
      BoxShadow(
        color: Color(0x667C4DFF),
        blurRadius: 40,
        offset: Offset(0, 14),
        spreadRadius: -12,
      ),
    ],
    isLight: false,
  );

  static const dark = CzColors(
    base: Color(0xFF0E1015),
    glowA: Color(0x00000000),
    glowB: Color(0x00000000),
    panel: Color(0xFF161920),
    panel2: Color(0xFF1C2029),
    border: Color(0xFF262B36),
    borderStrong: Color(0xFF3A4150),
    text: Color(0xFFE8EAF0),
    muted: Color(0xFF9AA1B0),
    faint: Color(0xFF6B7280),
    accent: Color(0xFF7C6CFF),
    accentText: Color(0xFFA59BFF),
    accentGrad: LinearGradient(colors: [Color(0xFF7C6CFF), Color(0xFF5B7CFF)]),
    heroGrad: LinearGradient(
      begin: Alignment.topLeft,
      end: Alignment.bottomRight,
      colors: [Color(0xFF191C26), Color(0xFF1D2130), Color(0xFF171A23)],
    ),
    heroBorder: Color(0xFF2C3242),
    heroText: Color(0xFFF3F4F8),
    heroMuted: Color(0xFFB5BCCB),
    zenGrad: LinearGradient(colors: [Color(0xFFA59BFF), Color(0xFFC4B5FD)]),
    glass: Color(0x0DFFFFFF),
    glassBorder: Color(0x1FFFFFFF),
    track: Color(0xFF252A35),
    mcBase: Color(0xFF1A1E27),
    codeBg: Color(0xFF0B0D12),
    navBg: Color(0xD912141A),
    glow: [
      BoxShadow(
        color: Color(0x99000000),
        blurRadius: 30,
        offset: Offset(0, 12),
        spreadRadius: -16,
      ),
    ],
    isLight: false,
  );

  static const light = CzColors(
    base: Color(0xFFF4F5FB),
    glowA: Color(0x1A7C4DFF),
    glowB: Color(0x00000000),
    panel: Color(0xFFFFFFFF),
    panel2: Color(0xFFF6F6FC),
    border: Color(0xFFE5E5F0),
    borderStrong: Color(0xFFC9C4EE),
    text: Color(0xFF15162B),
    muted: Color(0xFF5E6178),
    faint: Color(0xFF9497AD),
    accent: Color(0xFF6D4AFF),
    accentText: Color(0xFF5B3DF0),
    accentGrad: LinearGradient(colors: [Color(0xFF7C4DFF), Color(0xFF5B6CFF)]),
    heroGrad: LinearGradient(
      begin: Alignment.topLeft,
      end: Alignment.bottomRight,
      colors: [Color(0xFFECE6FF), Color(0xFFE1E4FF), Color(0xFFDFF2FF)],
    ),
    heroBorder: Color(0xFFD9D2FF),
    heroText: Color(0xFF15162B),
    heroMuted: Color(0xFF4B4F6B),
    zenGrad: LinearGradient(colors: [Color(0xFF6D4AFF), Color(0xFFA855F7)]),
    glass: Color(0x8CFFFFFF),
    glassBorder: Color(0xE6FFFFFF),
    track: Color(0xFFECEBF6),
    mcBase: Color(0xFFFFFFFF),
    codeBg: Color(0xFF0F1222),
    navBg: Color(0xD9FFFFFF),
    glow: [
      BoxShadow(
        color: Color(0x406D4AFF),
        blurRadius: 30,
        offset: Offset(0, 12),
        spreadRadius: -14,
      ),
    ],
    isLight: true,
  );

  @override
  CzColors copyWith() => this;

  @override
  CzColors lerp(ThemeExtension<CzColors>? other, double t) =>
      t < 0.5 ? this : (other as CzColors? ?? this);
}

extension CzContext on BuildContext {
  CzColors get cz => Theme.of(this).extension<CzColors>()!;
}

ThemeData buildTheme(AppTheme t) {
  final c = switch (t) {
    AppTheme.neo => CzColors.neo,
    AppTheme.dark => CzColors.dark,
    AppTheme.light => CzColors.light,
  };
  final scheme =
      ColorScheme.fromSeed(
        seedColor: c.accent,
        brightness: c.isLight ? Brightness.light : Brightness.dark,
      ).copyWith(
        primary: c.accent,
        surface: c.base,
        onSurface: c.text,
        onSurfaceVariant: c.muted,
        outlineVariant: c.border,
        surfaceContainerHigh: c.panel2,
      );
  return ThemeData(
    colorScheme: scheme,
    scaffoldBackgroundColor: Colors.transparent,
    extensions: [c],
    appBarTheme: AppBarTheme(
      backgroundColor: Colors.transparent,
      surfaceTintColor: Colors.transparent,
      foregroundColor: c.text,
      elevation: 0,
      scrolledUnderElevation: 0,
    ),
    dividerColor: c.border,
    dialogTheme: DialogThemeData(
      backgroundColor: c.isLight ? Colors.white : const Color(0xFF17123A),
    ),
    bottomSheetTheme: BottomSheetThemeData(
      backgroundColor: c.isLight ? Colors.white : const Color(0xFF150F3A),
      surfaceTintColor: Colors.transparent,
    ),
    popupMenuTheme: PopupMenuThemeData(
      color: c.isLight ? Colors.white : const Color(0xFF17123A),
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: c.border),
      ),
    ),
    snackBarTheme: const SnackBarThemeData(behavior: SnackBarBehavior.floating),
  );
}
