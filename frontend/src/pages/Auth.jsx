import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { login, register } from "../auth";

function AuthShell({ title, subtitle, children, footer }) {
  return (
    <div className="min-h-screen grid place-items-center bg-slate-50 p-6">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex items-center gap-2 text-slate-900">
          <span className="text-2xl text-brand-500">◆</span>
          <span className="font-semibold">Autonomous ML Platform</span>
        </div>
        <div className="card">
          <h1 className="text-xl font-semibold">{title}</h1>
          <p className="muted mt-1 mb-5">{subtitle}</p>
          {children}
        </div>
        <p className="mt-4 text-center text-sm text-slate-600">{footer}</p>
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

function useSubmit(action) {
  const navigate = useNavigate();
  const location = useLocation();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await action(new FormData(e.currentTarget));
      navigate(location.state?.from || "/datasets", { replace: true });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };
  return { submit, error, busy };
}

export function Login() {
  const { submit, error, busy } = useSubmit((f) => login(f.get("email"), f.get("password")));
  return (
    <AuthShell
      title="Log in"
      subtitle="Welcome back."
      footer={
        <>
          New here? <Link className="link" to="/register">Create an account</Link>
        </>
      }
    >
      <form onSubmit={submit}>
        <Field label="Email" name="email" type="email" autoComplete="email" autoFocus />
        <Field label="Password" name="password" type="password" autoComplete="current-password" />
        {error && <div className="error-box mb-3">⚠ {error}</div>}
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Logging in..." : "Log in"}
        </button>
      </form>
    </AuthShell>
  );
}

export function Register() {
  const { submit, error, busy } = useSubmit((f) =>
    register(f.get("full_name"), f.get("email"), f.get("password"))
  );
  return (
    <AuthShell
      title="Create your account"
      subtitle="You get your own organization and a Default workspace."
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
        {error && <div className="error-box mb-3">⚠ {error}</div>}
        <button className="button w-full justify-center" disabled={busy}>
          {busy ? "Creating..." : "Create account"}
        </button>
      </form>
    </AuthShell>
  );
}
