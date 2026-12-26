import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { LogoMark } from "../components/Logo";
import { AccentBar, Loader } from "../components/ui";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { acceptInvite, login, register, resetPassword } from "../auth";
import { api } from "../api";

function AuthShell({ title, subtitle, children, footer }) {
  return (
    <div className="min-h-screen grid place-items-center bg-canvas p-6">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex flex-col items-center gap-3 text-center">
          <LogoMark size={56} />
          <div>
            <div className="text-2xl font-semibold tracking-tight text-ink">
              ML <span className="text-brand-500">Engine</span>
            </div>
            <div className="muted text-sm">Upload data, let AI agents build a model, approve each step.</div>
          </div>
        </div>
        <div className="card overflow-hidden">
          <AccentBar className="-mx-6 -mt-5 mb-5 rounded-none" />
          <h1 className="text-xl font-semibold">{title}</h1>
          {subtitle && <p className="muted mt-1 mb-5">{subtitle}</p>}
          {children}
        </div>
        {footer && <p className="mt-4 text-center text-sm text-slate-600">{footer}</p>}
      </div>
    </div>
  );
}

function Field({ label, ...props }) {
  return (
    <label className="field mb-3">
      <span>{label}</span>
      <input className="input" required {...props} />
    </label>
  );
}

const PASSWORD_HINT = "New password (at least 10 characters, letters and numbers/symbols)";

// Sign-up mode (open / approval / closed) and whether email links work
function useAuthConfig() {
  return useQuery({ queryKey: ["auth-config"], queryFn: api.authConfig, staleTime: 5 * 60 * 1000 });
}

function useSubmit(action, after) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const result = await action(new FormData(e.currentTarget));
      after?.(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };
  return { submit, error, busy };
}

function useGoIn() {
  const navigate = useNavigate();
  const location = useLocation();
  return () => navigate(location.state?.from || "/datasets", { replace: true });
}

function ErrorLine({ error }) {
  return error ? <div className="error-box mb-3">⚠ {error}</div> : null;
}

function Done({ title, children, action }) {
  return (
    <AuthShell title={title}>
      <div className="callout mb-4 text-sm">{children}</div>
      {action}
    </AuthShell>
  );
}

export function Login() {
  const goIn = useGoIn();
  const config = useAuthConfig();
  const { submit, error, busy } = useSubmit((f) => login(f.get("email"), f.get("password")), goIn);
  const signup = config.data?.signup_mode !== "closed";
  return (
    <AuthShell
      title="Log in"
      subtitle="Welcome back."
      footer={
        signup ? (
          <>
            New here? <Link className="link" to="/register">Create an account</Link>
          </>
        ) : (
          "New accounts are created by invitation."
        )
      }
    >
      <form onSubmit={submit}>
        <Field label="Email" name="email" type="email" autoComplete="email" autoFocus />
        <Field label="Password" name="password" type="password" autoComplete="current-password" />
        <ErrorLine error={error} />
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Logging in..." : "Log in"}
        </button>
        {config.data?.email_enabled && (
          <p className="mt-3 text-center text-sm">
            <Link className="link" to="/forgot-password">
              Forgot your password?
            </Link>
          </p>
        )}
      </form>
    </AuthShell>
  );
}

export function Register() {
  const goIn = useGoIn();
  const config = useAuthConfig();
  const [pending, setPending] = useState(null);
  const { submit, error, busy } = useSubmit(
    (f) => register(f.get("full_name"), f.get("email"), f.get("password")),
    (result) => (result.pending ? setPending(result.message) : goIn())
  );

  if (config.isLoading) return <Loader text="Loading..." />;
  if (config.data?.signup_mode === "closed") {
    return (
      <Done title="Sign-up is closed" action={<Link className="button w-full justify-center" to="/login">Back to log in</Link>}>
        New accounts are created by invitation. Ask an admin of your organization to invite your email address.
      </Done>
    );
  }
  if (pending) {
    return (
      <Done title="Almost there" action={<Link className="button w-full justify-center" to="/login">Back to log in</Link>}>
        <strong>Your account is waiting for approval.</strong> {pending}
      </Done>
    );
  }
  const approval = config.data?.signup_mode === "approval";
  return (
    <AuthShell
      title="Create your account"
      subtitle={
        approval
          ? "A platform admin approves new accounts. You will get an email when yours is ready."
          : "You get your own organization and a Default workspace."
      }
      footer={
        <>
          Already have an account? <Link className="link" to="/login">Log in</Link>
        </>
      }
    >
      <form onSubmit={submit}>
        <Field label="Full name" name="full_name" autoComplete="name" autoFocus />
        <Field label="Email" name="email" type="email" autoComplete="email" />
        <Field
          label="Password (at least 10 characters, letters and numbers/symbols)"
          name="password"
          type="password"
          minLength={10}
          autoComplete="new-password"
        />
        <ErrorLine error={error} />
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Creating..." : approval ? "Ask for an account" : "Create account"}
        </button>
      </form>
    </AuthShell>
  );
}

export function ForgotPassword() {
  const [sent, setSent] = useState("");
  const { submit, error, busy } = useSubmit((f) => api.forgotPassword(f.get("email")), (r) => setSent(r.message));
  if (sent) {
    return (
      <Done title="Check your email" action={<Link className="button w-full justify-center" to="/login">Back to log in</Link>}>
        {sent} The link works once, for a short time. Look in the spam folder too.
      </Done>
    );
  }
  return (
    <AuthShell
      title="Forgot your password?"
      subtitle="Enter your email and we send you a link to set a new one."
      footer={<Link className="link" to="/login">Back to log in</Link>}
    >
      <form onSubmit={submit}>
        <Field label="Email" name="email" type="email" autoComplete="email" autoFocus />
        <ErrorLine error={error} />
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Sending..." : "Send the link"}
        </button>
      </form>
    </AuthShell>
  );
}

export function ResetPassword() {
  const [params] = useSearchParams();
  const token = params.get("token") || "";
  const [done, setDone] = useState(false);
  const { submit, error, busy } = useSubmit(async (f) => {
    if (f.get("password") !== f.get("again")) throw new Error("The two passwords are not the same");
    await resetPassword(token, f.get("password"));
  }, () => setDone(true));
  if (done) {
    return (
      <Done title="Password changed" action={<Link className="button w-full justify-center" to="/login">Log in</Link>}>
        Your new password is set. You were logged out everywhere; log in again with the new password.
      </Done>
    );
  }
  if (!token) {
    return (
      <Done title="Link incomplete" action={<Link className="button w-full justify-center" to="/forgot-password">Ask for a new link</Link>}>
        This page needs the link from the email. Open the email again and click the link, or ask for a new one.
      </Done>
    );
  }
  return (
    <AuthShell title="Set a new password" footer={<Link className="link" to="/login">Back to log in</Link>}>
      <form onSubmit={submit}>
        <Field label={PASSWORD_HINT} name="password" type="password" minLength={10} autoComplete="new-password" autoFocus />
        <Field label="The same password again" name="again" type="password" minLength={10} autoComplete="new-password" />
        <ErrorLine error={error} />
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Saving..." : "Save the new password"}
        </button>
      </form>
    </AuthShell>
  );
}

export function AcceptInvite() {
  const [params] = useSearchParams();
  const token = params.get("token") || "";
  const goIn = useGoIn();
  const info = useQuery({ queryKey: ["invite", token], queryFn: () => api.inviteInfo(token), enabled: !!token, retry: false });
  const { submit, error, busy } = useSubmit(
    (f) => acceptInvite({ token, password: f.get("password"), full_name: f.get("full_name") || null }),
    goIn
  );

  if (!token || info.error) {
    return (
      <Done title="This invite does not work" action={<Link className="button w-full justify-center" to="/login">Go to log in</Link>}>
        {info.error?.message || "The link is incomplete."} Ask the person who invited you to send a new invite.
      </Done>
    );
  }
  if (info.isLoading) return <Loader text="Opening your invite..." />;
  const invite = info.data;
  return (
    <AuthShell
      title={`Join ${invite.organization_name}`}
      subtitle={`You are invited as ${invite.role}, with the email ${invite.email}.`}
    >
      <form onSubmit={submit}>
        {invite.has_account ? (
          <Field label="Your password (you already have an account)" name="password" type="password" autoComplete="current-password" autoFocus />
        ) : (
          <>
            <Field label="Full name" name="full_name" autoComplete="name" autoFocus />
            <Field label={PASSWORD_HINT} name="password" type="password" minLength={10} autoComplete="new-password" />
          </>
        )}
        <ErrorLine error={error} />
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Joining..." : invite.has_account ? "Join with my account" : "Create my account and join"}
        </button>
      </form>
    </AuthShell>
  );
}
