// Ilma AI — বারবার ব্যবহার হওয়া উইজেট: কার্ড, গ্রেডিয়েন্ট বোতাম, চকচকে আইকন, মুকুট, ব্যাজ।

import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'theme.dart';

/// থিম অনুযায়ী পেছনের রং আর আলোর আভা
class CzBackground extends StatelessWidget {
  const CzBackground({super.key, required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return DecoratedBox(
      decoration: BoxDecoration(color: c.base),
      child: DecoratedBox(
        decoration: BoxDecoration(
          gradient: RadialGradient(
            center: const Alignment(0.9, -1.05),
            radius: 1.1,
            colors: [c.glowA, c.glowA.withAlpha(0)],
          ),
        ),
        child: DecoratedBox(
          decoration: BoxDecoration(
            gradient: RadialGradient(
              center: const Alignment(-1.1, 1.1),
              radius: 1.0,
              colors: [c.glowB, c.glowB.withAlpha(0)],
            ),
          ),
          child: child,
        ),
      ),
    );
  }
}

/// সাধারণ কার্ড
class CzCard extends StatelessWidget {
  const CzCard({
    super.key,
    required this.child,
    this.padding = const EdgeInsets.all(18),
    this.onTap,
    this.radius = 20,
  });

  final Widget child;
  final EdgeInsets padding;
  final VoidCallback? onTap;
  final double radius;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final r = BorderRadius.circular(radius);
    return Container(
      decoration: BoxDecoration(
        color: c.panel,
        borderRadius: r,
        border: Border.all(color: c.border),
        boxShadow: c.isLight ? c.glow : null,
      ),
      child: Material(
        type: MaterialType.transparency,
        child: InkWell(
          borderRadius: r,
          onTap: onTap,
          child: Padding(padding: padding, child: child),
        ),
      ),
    );
  }
}

/// গ্রেডিয়েন্ট (বা outline) বোতাম
class CzButton extends StatelessWidget {
  const CzButton({
    super.key,
    required this.label,
    this.icon,
    this.trailing,
    this.onPressed,
    this.outline = false,
    this.height = 48,
    this.pill = true,
    this.foreground,
  });

  final String label;
  final IconData? icon;
  final IconData? trailing;
  final VoidCallback? onPressed;
  final bool outline;
  final double height;
  final bool pill;
  final Color? foreground;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final r = BorderRadius.circular(pill ? 999 : 12);
    final fg = foreground ?? (outline ? c.text : Colors.white);
    return Opacity(
      opacity: onPressed == null ? 0.5 : 1,
      child: Container(
        height: height,
        decoration: BoxDecoration(
          gradient: outline ? null : c.accentGrad,
          color: outline ? Colors.white.withAlpha(8) : null,
          borderRadius: r,
          border: outline ? Border.all(color: fg.withAlpha(90)) : null,
          boxShadow: outline
              ? null
              : [
                  BoxShadow(
                    color: c.accent.withAlpha(110),
                    blurRadius: 20,
                    offset: const Offset(0, 8),
                    spreadRadius: -8,
                  ),
                ],
        ),
        child: Material(
          type: MaterialType.transparency,
          child: InkWell(
            borderRadius: r,
            onTap: onPressed,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  if (icon != null) ...[
                    Icon(icon, size: 18, color: fg),
                    const SizedBox(width: 8),
                  ],
                  Flexible(
                    child: Text(
                      label,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: fg,
                        fontWeight: FontWeight.w700,
                        fontSize: 14.5,
                      ),
                    ),
                  ),
                  if (trailing != null) ...[
                    const SizedBox(width: 8),
                    Icon(trailing, size: 18, color: fg),
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// রঙিন "3D" আইকন — গ্রেডিয়েন্ট আর হালকা আভা
class GlossyIcon extends StatelessWidget {
  const GlossyIcon(
    this.icon, {
    super.key,
    required this.from,
    required this.to,
    this.size = 40,
  });

  final IconData icon;
  final Color from, to;
  final double size;

  @override
  Widget build(BuildContext context) {
    return ShaderMask(
      blendMode: BlendMode.srcIn,
      shaderCallback: (r) => LinearGradient(
        begin: Alignment.topLeft,
        end: Alignment.bottomRight,
        colors: [from, to],
      ).createShader(r),
      child: Icon(
        icon,
        size: size,
        color: Colors.white,
        shadows: [
          Shadow(
            color: to.withAlpha(150),
            blurRadius: 16,
            offset: const Offset(0, 6),
          ),
        ],
      ),
    );
  }
}

/// মুকুট (Material আইকনে নেই, তাই নিজে আঁকা)
class CrownIcon extends StatelessWidget {
  const CrownIcon({super.key, this.size = 22, this.color = CzColors.gold});

  final double size;
  final Color color;

  @override
  Widget build(BuildContext context) =>
      CustomPaint(size: Size.square(size), painter: _CrownPainter(color));
}

class _CrownPainter extends CustomPainter {
  _CrownPainter(this.color);

  final Color color;

  @override
  void paint(Canvas canvas, Size s) {
    final w = s.width, h = s.height;
    final path = Path()
      ..moveTo(w * 0.12, h * 0.32)
      ..lineTo(w * 0.30, h * 0.50)
      ..lineTo(w * 0.50, h * 0.20)
      ..lineTo(w * 0.70, h * 0.50)
      ..lineTo(w * 0.88, h * 0.32)
      ..lineTo(w * 0.80, h * 0.80)
      ..lineTo(w * 0.20, h * 0.80)
      ..close();
    canvas.drawPath(
      path,
      Paint()
        ..color = color
        ..style = PaintingStyle.fill,
    );
    canvas.drawPath(
      path,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = w * 0.06
        ..strokeJoin = StrokeJoin.round,
    );
  }

  @override
  bool shouldRepaint(_CrownPainter old) => old.color != color;
}

/// ছোট ব্যাজ: Free / Soon / Offline / ডাউনলোড %
class CzBadge extends StatelessWidget {
  const CzBadge(this.text, {super.key, required this.color});

  final String text;
  final Color color;

  factory CzBadge.forModel(ModelInfo m, bool plansEnabled) {
    if (m.status == 'off') {
      return const CzBadge('Soon', color: Color(0xFF8E89B5));
    }
    if (m.status == 'downloading') {
      return CzBadge(
        m.detail.replaceFirst(RegExp(r'^Downloading\s*'), ''),
        color: CzColors.warn,
      );
    }
    if (m.status == 'error') {
      return const CzBadge('Offline', color: CzColors.err);
    }
    if (plansEnabled && m.tier != 'free') {
      return CzBadge(
        m.tier == 'max' ? 'Max' : 'Pro',
        color: const Color(0xFF22D3EE),
      );
    }
    return const CzBadge('Free', color: CzColors.ok);
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
      decoration: BoxDecoration(
        color: color.withAlpha(36),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: color.withAlpha(90)),
      ),
      child: Text(
        text,
        style: TextStyle(
          color: color,
          fontSize: 11.5,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}

/// গ্রেডিয়েন্ট লেখা
class GradientText extends StatelessWidget {
  const GradientText(
    this.text, {
    super.key,
    required this.gradient,
    required this.style,
  });

  final String text;
  final Gradient gradient;
  final TextStyle style;

  @override
  Widget build(BuildContext context) => ShaderMask(
    blendMode: BlendMode.srcIn,
    shaderCallback: (r) => gradient.createShader(r),
    child: Text(text, style: style.copyWith(color: Colors.white)),
  );
}

/// ব্র্যান্ড: 3D লোগো + "Ilma AI"
class BrandMark extends StatelessWidget {
  const BrandMark({super.key, this.size = 36});

  final double size;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Image.asset('assets/logo.webp', width: size, height: size),
        const SizedBox(width: 6),
        Text(
          'Ilma ',
          style: TextStyle(
            fontSize: size * 0.58,
            fontWeight: FontWeight.w800,
            color: c.text,
            letterSpacing: -0.5,
          ),
        ),
        GradientText(
          'AI',
          gradient: c.zenGrad,
          style: TextStyle(
            fontSize: size * 0.58,
            fontWeight: FontWeight.w800,
            letterSpacing: -0.5,
          ),
        ),
        const SizedBox(width: 4),
        Text(
          'AI',
          style: TextStyle(
            fontSize: size * 0.36,
            fontWeight: FontWeight.w700,
            color: c.muted,
          ),
        ),
      ],
    );
  }
}

/// ধীরে ধীরে ওপর-নিচ ভাসা (হিরো ছবির জন্য)
class Floating extends StatefulWidget {
  const Floating({
    super.key,
    required this.child,
    this.distance = 8,
    this.seconds = 6,
  });

  final Widget child;
  final double distance;
  final int seconds;

  @override
  State<Floating> createState() => _FloatingState();
}

class _FloatingState extends State<Floating>
    with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(
    vsync: this,
    duration: Duration(seconds: widget.seconds),
  )..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (MediaQuery.of(context).disableAnimations) return widget.child;
    return AnimatedBuilder(
      animation: _c,
      builder: (_, child) => Transform.translate(
        offset: Offset(0, math.sin(_c.value * 2 * math.pi) * widget.distance),
        child: child,
      ),
      child: widget.child,
    );
  }
}

/// মডেল কার্ডের নিচের ঢেউ
class WavePainter extends CustomPainter {
  WavePainter(this.color);

  final Color color;

  @override
  void paint(Canvas canvas, Size s) {
    final p = Path()
      ..moveTo(0, s.height * 0.75)
      ..cubicTo(
        s.width * 0.2,
        s.height * 0.35,
        s.width * 0.35,
        s.height,
        s.width * 0.55,
        s.height * 0.6,
      )
      ..cubicTo(
        s.width * 0.75,
        s.height * 0.2,
        s.width * 0.85,
        s.height * 0.15,
        s.width,
        s.height * 0.4,
      )
      ..lineTo(s.width, s.height)
      ..lineTo(0, s.height)
      ..close();
    canvas.drawPath(p, Paint()..color = color);
  }

  @override
  bool shouldRepaint(WavePainter old) => old.color != color;
}

/// সেকশনের শিরোনাম (আইকন + লেখা + ডানে লিংক)
class SectionHead extends StatelessWidget {
  const SectionHead({
    super.key,
    required this.icon,
    required this.title,
    this.subtitle,
    this.action,
    this.onAction,
    this.iconColor,
  });

  final IconData icon;
  final String title;
  final String? subtitle;
  final String? action;
  final VoidCallback? onAction;
  final Color? iconColor;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Row(
      children: [
        Icon(icon, color: iconColor ?? c.accentText, size: 22),
        const SizedBox(width: 10),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: TextStyle(
                  fontSize: 17,
                  fontWeight: FontWeight.w700,
                  color: c.text,
                ),
              ),
              if (subtitle != null)
                Text(
                  subtitle!,
                  style: TextStyle(fontSize: 12.5, color: c.muted),
                ),
            ],
          ),
        ),
        if (action != null)
          TextButton(
            onPressed: onAction,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  action!,
                  style: TextStyle(
                    color: c.accentText,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(width: 4),
                Icon(
                  Icons.arrow_forward_rounded,
                  size: 16,
                  color: c.accentText,
                ),
              ],
            ),
          ),
      ],
    );
  }
}
