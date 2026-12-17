# AI Development Rules for ModelMesh

## Core Principles

1. **Implement one phase at a time.** Complete each phase fully before moving to the next. Do not create placeholder implementations for future phases.

2. **Never guess external API formats.** Always consult official documentation (e.g., OpenAI API reference) when implementing API-compatible endpoints. Cite the documentation used.

3. **Keep secrets in .env.** Never hardcode API keys, credentials, or sensitive configuration in source code. Use python-dotenv for configuration.

4. **Avoid unnecessary dependencies.** Only add packages that are actively used. Keep the dependency tree minimal and auditable.

5. **Keep architecture modular and understandable.** Use clear separation of concerns: config, schemas, errors, providers, registry, API. Each module has a single responsibility.

6. **Run tests before reporting success.** All tests must pass. Do not claim features work without verification.

7. **Never claim unimplemented features work.** Be honest about what is implemented vs. planned. Use TODO comments only where future integration genuinely belongs.

## Code Quality Standards

- Type hints on all functions and public methods
- Short, useful docstrings for public APIs
- Small, focused functions (prefer < 30 lines)
- Clear, descriptive variable names
- No unnecessary abstractions or indirection
- No unused imports or dead code
- No hardcoded secrets or credentials
- No `print()` in application code (use logging)
- No swallowed exceptions without handling
- No fake/mocked functionality in production code
- No unnecessary global mutable state

## Testing Requirements

- Tests must not require internet access or paid APIs
- Keep mock latency at zero or near-zero in tests
- Tests should complete in under 5 seconds total
- Use deterministic seeds for reproducible tests
- Test both success and failure paths

## Git Practices

- Initialize git only after successful verification
- Use conventional commit messages
- Three logical commits for P0+P1:
  1. `chore: project scaffold and documentation`
  2. `feat: schemas and mock provider abstraction`
  3. `feat: OpenAI-compatible chat and models endpoints`
- Do not push to remote without explicit instruction
- Ensure .env is never tracked

## Documentation

- Update PROGRESS.md after each phase
- Keep README.md concise (max 15 lines)
- Document limitations and known issues honestly
- Include verification steps in final report